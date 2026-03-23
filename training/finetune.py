#!/usr/bin/env python3
"""Fine-tuning workflow for GR00T N1.5 on the 6-DOF robotic hand.

Adapted from the NVIDIA Isaac GR00T fine-tuning pipeline for a custom
hand embodiment with 6 joints: index, middle, ring, pinky, thumb_curl,
thumb_sweep.

This script:
1. Validates the dataset (LeRobot format with hand_6dof robot type)
2. Loads the GR00T N1.5 3B VLA model
3. Configures fine-tuning (projector + diffusion head by default)
4. Runs training with configurable steps, batch size, and learning rate
5. Saves checkpoints to OUTPUT_DIR (EFS or local)
"""

import os
import sys
import json
import logging
from pathlib import Path

import torch
from transformers import TrainingArguments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


class HandFinetuneWorkflow:
    """Fine-tuning workflow for the 6-DOF hand embodiment."""

    def __init__(self):
        self.dataset_dir = os.getenv("DATASET_LOCAL_DIR")
        self.output_dir = os.getenv("OUTPUT_DIR", "/workspace/checkpoints")
        self.max_steps = int(os.getenv("MAX_STEPS", "6000"))
        self.save_steps = int(os.getenv("SAVE_STEPS", "2000"))
        self.num_gpus = int(os.getenv("NUM_GPUS", "1"))
        self.batch_size = int(os.getenv("BATCH_SIZE", "32"))
        self.learning_rate = float(os.getenv("LEARNING_RATE", "1e-4"))
        self.base_model = os.getenv("BASE_MODEL_PATH", "nvidia/GR00T-N1.5-3B")
        self.data_config = os.getenv("DATA_CONFIG", "hand_6dof_singlecam")
        self.embodiment_tag = os.getenv("EMBODIMENT_TAG", "new_embodiment")
        self.video_backend = os.getenv("VIDEO_BACKEND", "torchvision_av")
        self.report_to = os.getenv("REPORT_TO", "tensorboard")

        # Fine-tuning targets
        self.tune_llm = os.getenv("TUNE_LLM", "false").lower() == "true"
        self.tune_visual = os.getenv("TUNE_VISUAL", "false").lower() == "true"
        self.tune_projector = os.getenv("TUNE_PROJECTOR", "true").lower() == "true"
        self.tune_diffusion = os.getenv("TUNE_DIFFUSION_MODEL", "true").lower() == "true"

        # LoRA
        self.lora_rank = int(os.getenv("LORA_RANK", "0"))
        self.lora_alpha = int(os.getenv("LORA_ALPHA", "16"))
        self.lora_dropout = float(os.getenv("LORA_DROPOUT", "0.1"))

        # Other
        self.weight_decay = float(os.getenv("WEIGHT_DECAY", "1e-5"))
        self.warmup_ratio = float(os.getenv("WARMUP_RATIO", "0.05"))
        self.num_workers = int(os.getenv("DATALOADER_NUM_WORKERS", "8"))
        self.resume = os.getenv("RESUME", "false").lower() == "true"

        self._validate()

    def _validate(self):
        if not self.dataset_dir:
            raise ValueError("DATASET_LOCAL_DIR is required")
        logger.info(f"Dataset: {self.dataset_dir}")
        logger.info(f"Output:  {self.output_dir}")
        logger.info(f"Model:   {self.base_model}")
        logger.info(f"Config:  {self.data_config}")
        logger.info(f"Steps:   {self.max_steps}, Batch: {self.batch_size}, LR: {self.learning_rate}")

    def ensure_modality_json(self):
        """Create modality.json if missing (required by GR00T data loader)."""
        meta_dir = os.path.join(self.dataset_dir, "meta")
        modality_path = os.path.join(meta_dir, "modality.json")

        if not os.path.exists(modality_path):
            os.makedirs(meta_dir, exist_ok=True)
            modality = {
                "state": {"hand": {"start": 0, "end": 6}},
                "action": {"hand": {"start": 0, "end": 6}},
                "video": {"front": {"original_key": "observation.images.front"}},
                "annotation": {"human.task_description": {"original_key": "task_index"}},
            }
            with open(modality_path, "w") as f:
                json.dump(modality, f, indent=2)
            logger.info(f"Created modality.json at {modality_path}")

    def train(self):
        """Run the fine-tuning pipeline."""
        from gr00t.data.dataset import LeRobotSingleDataset
        from gr00t.data.schema import EmbodimentTag
        from gr00t.experiment.data_config import load_data_config
        from gr00t.experiment.runner import TrainRunner
        from gr00t.model.gr00t_n1 import GR00T_N1_5
        from gr00t.utils.peft import get_lora_model

        self.ensure_modality_json()

        # Load dataset
        embodiment_tag = EmbodimentTag(self.embodiment_tag)
        data_config_cls = load_data_config(self.data_config)
        modality_configs = data_config_cls.modality_config()
        transforms = data_config_cls.transform()

        train_dataset = LeRobotSingleDataset(
            dataset_path=os.path.abspath(self.dataset_dir),
            modality_configs=modality_configs,
            transforms=transforms,
            embodiment_tag=embodiment_tag,
            video_backend=self.video_backend,
        )
        logger.info(f"Loaded dataset: {len(train_dataset)} samples")

        # Load model
        model = GR00T_N1_5.from_pretrained(
            pretrained_model_name_or_path=self.base_model,
            tune_llm=self.tune_llm,
            tune_visual=self.tune_visual,
            tune_projector=self.tune_projector,
            tune_diffusion_model=self.tune_diffusion,
        )

        # Adjust action horizon to match data config
        data_action_horizon = len(data_config_cls.action_indices)
        if data_action_horizon != model.action_head.config.action_horizon:
            logger.info(f"Adjusting action horizon: {model.action_head.config.action_horizon} → {data_action_horizon}")
            from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHead

            new_config = model.action_head.config
            new_config.action_horizon = data_action_horizon
            new_head = FlowmatchingActionHead(new_config)
            new_head.load_state_dict(model.action_head.state_dict(), strict=False)
            model.action_head = new_head
            model.config.action_horizon = data_action_horizon
            model.action_horizon = data_action_horizon
            model.config.action_head_cfg["action_horizon"] = data_action_horizon
            model.action_head.set_trainable_parameters(
                tune_projector=self.tune_projector,
                tune_diffusion_model=self.tune_diffusion,
            )

        model.compute_dtype = "bfloat16"
        model.config.compute_dtype = "bfloat16"

        # Optional LoRA
        if self.lora_rank > 0:
            model = get_lora_model(
                model, rank=self.lora_rank,
                lora_alpha=self.lora_alpha, lora_dropout=self.lora_dropout,
            )

        # Training arguments
        os.makedirs(self.output_dir, exist_ok=True)
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            remove_unused_columns=False,
            bf16=True, tf32=True,
            per_device_train_batch_size=self.batch_size,
            dataloader_num_workers=self.num_workers,
            dataloader_pin_memory=False,
            optim="adamw_torch",
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            lr_scheduler_type="cosine",
            logging_steps=10,
            max_steps=self.max_steps,
            save_strategy="steps",
            save_steps=self.save_steps,
            save_total_limit=5,
            report_to=self.report_to,
            seed=42,
            do_eval=False,
        )

        experiment = TrainRunner(
            train_dataset=train_dataset,
            model=model,
            training_args=training_args,
            resume_from_checkpoint=self.resume,
        )
        experiment.train()
        logger.info("Training complete.")

    def run(self):
        try:
            self.train()
        except Exception as e:
            logger.error(f"Training failed: {e}")
            sys.exit(1)


if __name__ == "__main__":
    workflow = HandFinetuneWorkflow()
    workflow.run()
