# Embodied AI Robotic Hand

An end-to-end platform for training and deploying AI-controlled dexterous robotic hand manipulation using NVIDIA Isaac GR00T N1.5 on AWS.

This project combines real-time hand tracking, teleoperation data collection, cloud-based model fine-tuning, and autonomous motor control to create an AI-powered 3D-printed robotic hand with 6 degrees of freedom.

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  Data Collection │────▶│  Model Training  │────▶│  Autonomous Control │
│  (Teleoperation) │     │  (AWS Batch)     │     │  (Inference)        │
└─────────────────┘     └──────────────────┘     └─────────────────────┘
        │                        │                         │
   MediaPipe +            GR00T N1.5 VLA           Trained model +
   Serial motors          Fine-tuning on           Camera → Motor
   Record episodes         GPU instances            commands
```

## Hardware

- 3D-printed articulated hand (5-finger, 6-DOF)
- 4x MightyZAP linear actuators (index, middle, ring, pinky) via ESP32
- 1x MightyZAP actuator for thumb curl via ESP32
- 1x MightyZAP actuator for thumb sweep/abduction via ESP32
- USB webcam for hand pose tracking and visual observation

## Motor Configuration

| Motor | Joint | Serial Device | Protocol | ID |
|-------|-------|---------------|----------|----|
| 0 | Index finger | `/dev/cu.usbserial-0001` | `m {id} {pos} {speed}` | 0 |
| 1 | Middle finger | `/dev/cu.usbserial-0001` | `m {id} {pos} {speed}` | 1 |
| 2 | Ring finger | `/dev/cu.usbserial-0001` | `m {id} {pos} {speed}` | 2 |
| 3 | Pinky finger | `/dev/cu.usbserial-0001` | `m {id} {pos} {speed}` | 3 |
| 4 | Thumb curl | `/dev/cu.usbmodem*` | `T {target}` | - |
| 5 | Thumb sweep | `/dev/cu.usbmodem*` | `T {target}` | - |

## Project Structure

```
├── hand_control/              # Unified hand control module
│   ├── __init__.py
│   ├── controller.py          # Main 6-DOF hand controller
│   ├── calibration.py         # Interactive calibration tool
│   ├── serial_interface.py    # Serial communication abstraction
│   └── hand_tracker.py        # MediaPipe hand tracking wrapper
├── data_collection/           # Teleoperation data recording
│   ├── __init__.py
│   ├── recorder.py            # Record episodes in LeRobot format
│   └── visualize.py           # Dataset visualization and validation
├── training/                  # GR00T fine-tuning pipeline
│   ├── finetune.py            # Fine-tuning workflow script
│   ├── Dockerfile             # Training container (CUDA 12.4.1)
│   ├── run_finetune.sh        # Entrypoint with dataset resolution
│   ├── env.example            # Configurable training parameters
│   └── infra/                 # AWS CDK infrastructure
│       ├── app.py
│       ├── batch_stack.py     # AWS Batch compute environment
│       ├── codebuild_stack.py # Container image build pipeline
│       ├── buildspec.yml      # CodeBuild build specification
│       ├── requirements.txt   # CDK dependencies
│       └── cdk.json
├── inference/                 # Model deployment and autonomous control
│   ├── __init__.py
│   └── autonomous.py          # Run trained model on physical hand
├── config/                    # Calibration and robot configuration
│   ├── calibration.json       # Finger angle calibration data
│   ├── robot_config.json      # Robot embodiment definition
│   └── modality.json          # GR00T data modality mapping
├── dataset/                   # Sample training dataset (LeRobot format)
│   ├── meta/
│   │   ├── info.json
│   │   ├── modality.json
│   │   ├── episodes.jsonl
│   │   └── tasks.jsonl
│   └── data/
│       └── chunk-000/
├── requirements.txt
├── setup.py
└── .gitignore
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Calibrate the Hand

Connect the hand hardware and run the interactive calibration:

```bash
python -m hand_control.calibration
```

Press 1-6 to select a joint, `o` to set the open position, `c` to set the closed position.

### 3. Teleoperation Control

Run the unified hand controller to verify hardware:

```bash
python -m hand_control.controller
```

### 4. Collect Training Data

Record teleoperation episodes for model training:

```bash
python -m data_collection.recorder --task "close hand" --episodes 50
```

### 5. Fine-tune GR00T Model

Build the training container and launch on AWS Batch:

```bash
cd training/infra
pip install -r requirements.txt
cdk deploy HandFinetuneStack
```

Submit a training job:

```bash
aws batch submit-job \
  --job-name hand-finetune \
  --job-queue HandFinetuneQueue \
  --job-definition HandFinetuneJob \
  --container-overrides '{
    "environment": [
      {"name": "DATASET_S3_URI", "value": "s3://your-bucket/hand-dataset"},
      {"name": "DATA_CONFIG", "value": "hand_6dof_singlecam"},
      {"name": "EMBODIMENT_TAG", "value": "new_embodiment"},
      {"name": "MAX_STEPS", "value": "6000"}
    ]
  }'
```

### 6. Run Autonomous Control

Deploy the trained model for autonomous hand control:

```bash
python -m inference.autonomous --checkpoint path/to/checkpoint
```

## Training Configuration

The GR00T N1.5 3B vision-language-action model is fine-tuned with a custom embodiment configuration for the 6-DOF hand. Key training parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_STEPS` | 6000 | Total training steps |
| `BATCH_SIZE` | 32 | Per-device batch size |
| `LEARNING_RATE` | 1e-4 | AdamW learning rate |
| `DATA_CONFIG` | `hand_6dof_singlecam` | Custom hand data config |
| `TUNE_PROJECTOR` | true | Fine-tune action head projector |
| `TUNE_DIFFUSION_MODEL` | true | Fine-tune action head DiT |

## Dataset Format

Training data follows the [LeRobot](https://github.com/huggingface/lerobot) format:

- **Actions**: 6-DOF joint positions `[index, middle, ring, pinky, thumb_curl, thumb_sweep]` normalized to `[0, 1]`
- **Observations**: Joint state (6 floats) + front camera image (480x640x3)
- **Task annotations**: Natural language task descriptions (e.g., "close hand", "pinch grip")

## AWS Infrastructure

The training pipeline runs on AWS using:

- **AWS Batch** with NVIDIA L40S GPU instances (g6e family)
- **Amazon EFS** for persistent checkpoint storage
- **AWS CodeBuild** for automated container builds
- **Amazon ECR** for container image registry

## References

- [Embodied AI Blog Series - Part 1](https://aws.amazon.com/blogs/spatial/embodied-ai-blog-series-part-1/)
- [NVIDIA Isaac GR00T](https://developer.nvidia.com/isaac/gr00t)
- [LeRobot Dataset Format](https://github.com/huggingface/lerobot)
- [MightyZAP Actuator Documentation](https://mightyzap.com/)
