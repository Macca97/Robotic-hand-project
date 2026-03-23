#!/bin/bash
# Fine-tuning entrypoint for 6-DOF robotic hand with GR00T N1.5
# Handles dataset resolution, training execution, and model upload
#
# Dataset source priority:
#   1) DATASET_LOCAL_DIR (pre-mounted or bundled)
#   2) DATASET_S3_URI   (sync from S3)
#   3) HF_DATASET_ID    (download from Hugging Face)

set -e

echo "=========================================="
echo "Hand 6-DOF Fine-tuning Workflow"
echo "=========================================="

echo "Configuration:"
echo "  DATASET_LOCAL_DIR: ${DATASET_LOCAL_DIR}"
echo "  DATASET_S3_URI:    ${DATASET_S3_URI}"
echo "  HF_DATASET_ID:     ${HF_DATASET_ID}"
echo "  OUTPUT_DIR:        ${OUTPUT_DIR}"
echo "  MAX_STEPS:         ${MAX_STEPS}"
echo "  BATCH_SIZE:        ${BATCH_SIZE}"
echo "  LEARNING_RATE:     ${LEARNING_RATE}"
echo "  DATA_CONFIG:       ${DATA_CONFIG}"
echo "  BASE_MODEL_PATH:   ${BASE_MODEL_PATH}"
echo "  UPLOAD_TARGET:     ${UPLOAD_TARGET}"
echo "  NUM_GPUS:          ${NUM_GPUS}"
echo ""
echo "Fine-tuning targets:"
echo "  TUNE_PROJECTOR:       ${TUNE_PROJECTOR}"
echo "  TUNE_DIFFUSION_MODEL: ${TUNE_DIFFUSION_MODEL}"
echo "  TUNE_LLM:            ${TUNE_LLM}"
echo "  TUNE_VISUAL:         ${TUNE_VISUAL}"
echo "  LORA_RANK:           ${LORA_RANK}"
echo "=========================================="

# GPU check
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:"
    nvidia-smi
    echo "=========================================="
else
    echo "WARNING: nvidia-smi not found — GPU may not be available."
fi

# WandB validation
if [ "$REPORT_TO" = "wandb" ] && [ -z "$WANDB_API_KEY" ]; then
    echo "ERROR: WANDB_API_KEY required when REPORT_TO=wandb"
    exit 1
fi

# Upload target validation
UPLOAD_TARGET_LOWER=$(echo "${UPLOAD_TARGET:-none}" | tr '[:upper:]' '[:lower:]')
case "$UPLOAD_TARGET_LOWER" in
  hf|huggingface)
    [ -z "$HF_TOKEN" ] && echo "ERROR: HF_TOKEN required for HF upload" && exit 1
    [ -z "$HF_MODEL_REPO_ID" ] && echo "ERROR: HF_MODEL_REPO_ID required for HF upload" && exit 1
    ;;
  s3)
    [ -z "$S3_UPLOAD_URI" ] && echo "ERROR: S3_UPLOAD_URI required for S3 upload" && exit 1
    ;;
  none|skip|"") ;;
  *) echo "WARNING: Unknown UPLOAD_TARGET='$UPLOAD_TARGET'. Skipping upload."; UPLOAD_TARGET_LOWER=none ;;
esac

# HuggingFace auth
if [ -n "$HF_TOKEN" ] && { [ -n "$HF_DATASET_ID" ] || [ -n "$HF_MODEL_REPO_ID" ]; }; then
    echo "Authenticating to Hugging Face..."
    HF_CLI=hf
    command -v "$HF_CLI" >/dev/null 2>&1 || HF_CLI=huggingface-cli
    if [ "$HF_CLI" = "hf" ]; then
        hf auth login --token "$HF_TOKEN" --non-interactive || true
    else
        huggingface-cli login --token "$HF_TOKEN" || true
    fi
fi

# EFS mount check
DEFAULT_EFS_BASE="/mnt/efs"
if mountpoint -q "$DEFAULT_EFS_BASE" 2>/dev/null || grep -qs " $DEFAULT_EFS_BASE " /proc/mounts; then
    echo "EFS mount detected: $DEFAULT_EFS_BASE"
    export OUTPUT_DIR=${OUTPUT_DIR:-"$DEFAULT_EFS_BASE/hand/checkpoints"}
else
    echo "No EFS mount — using container-local storage."
    export OUTPUT_DIR=${OUTPUT_DIR:-"/workspace/checkpoints"}
fi
mkdir -p "$OUTPUT_DIR" || true

# ---- Dataset resolution ----
RESOLVED_DATASET_DIR=""

if [ -n "$DATASET_LOCAL_DIR" ] && [ -d "$DATASET_LOCAL_DIR" ] && [ -n "$(ls -A "$DATASET_LOCAL_DIR" 2>/dev/null)" ]; then
    RESOLVED_DATASET_DIR="$DATASET_LOCAL_DIR"
    echo "Using local dataset: $RESOLVED_DATASET_DIR"

elif [ -n "$DATASET_S3_URI" ]; then
    RESOLVED_DATASET_DIR="${DATASET_LOCAL_DIR:-/workspace/train}"
    mkdir -p "$RESOLVED_DATASET_DIR"
    echo "Syncing dataset from S3: $DATASET_S3_URI"
    aws s3 sync "$DATASET_S3_URI" "$RESOLVED_DATASET_DIR" --no-progress
    [ -z "$(ls -A "$RESOLVED_DATASET_DIR" 2>/dev/null)" ] && echo "ERROR: No files synced from S3" && exit 1

elif [ -n "$HF_DATASET_ID" ]; then
    RESOLVED_DATASET_DIR="${DATASET_LOCAL_DIR:-/workspace/train}"
    mkdir -p "$RESOLVED_DATASET_DIR"
    echo "Downloading dataset from HF: $HF_DATASET_ID"
    HF_CLI=hf
    command -v "$HF_CLI" >/dev/null 2>&1 || HF_CLI=huggingface-cli
    if [ "$HF_CLI" = "hf" ]; then
        hf download --repo-type dataset "$HF_DATASET_ID" --local-dir "$RESOLVED_DATASET_DIR" || { echo "ERROR: HF download failed"; exit 1; }
    else
        huggingface-cli download --repo-type dataset "$HF_DATASET_ID" --local-dir "$RESOLVED_DATASET_DIR" || { echo "ERROR: HF download failed"; exit 1; }
    fi
else
    echo "ERROR: No dataset source provided. Set DATASET_LOCAL_DIR, DATASET_S3_URI, or HF_DATASET_ID"
    exit 1
fi

export DATASET_LOCAL_DIR="$RESOLVED_DATASET_DIR"
export PYTHONPATH="/workspace:${PYTHONPATH}"

cd /workspace
echo "Starting fine-tuning..."
python scripts/finetune.py

# ---- Post-training: upload ----
echo "[Post-training] Model upload and cleanup"

CHECKPOINT_TO_UPLOAD="$OUTPUT_DIR"
if [ -d "$OUTPUT_DIR" ]; then
    LATEST_STEP=-1; LATEST_DIR=""
    for d in "$OUTPUT_DIR"/checkpoint-*; do
        [ -d "$d" ] || continue
        step=${d##*-}
        [[ "$step" =~ ^[0-9]+$ ]] && [ "$step" -gt "$LATEST_STEP" ] && LATEST_STEP=$step && LATEST_DIR="$d"
    done
    [ -n "$LATEST_DIR" ] && CHECKPOINT_TO_UPLOAD="$LATEST_DIR" && echo "Latest checkpoint: $CHECKPOINT_TO_UPLOAD"
fi

case "$UPLOAD_TARGET_LOWER" in
  s3)
    echo "Uploading to S3: $S3_UPLOAD_URI"
    aws s3 sync "$CHECKPOINT_TO_UPLOAD" "${S3_UPLOAD_URI%/}/" --no-progress
    ;;
  hf|huggingface)
    echo "Uploading to HF: $HF_MODEL_REPO_ID"
    HF_CLI=hf; command -v "$HF_CLI" >/dev/null 2>&1 || HF_CLI=huggingface-cli
    if [ "$HF_CLI" = "hf" ]; then
        hf upload --repo-type model "$HF_MODEL_REPO_ID" "$CHECKPOINT_TO_UPLOAD"
    else
        huggingface-cli upload --repo-type model "$HF_MODEL_REPO_ID" "$CHECKPOINT_TO_UPLOAD"
    fi
    ;;
  *) echo "Skipping upload." ;;
esac

# Cleanup
[ "${CLEANUP_DATASET}" = "true" ] && rm -rf "$DATASET_LOCAL_DIR" 2>/dev/null && echo "Cleaned dataset"
if [ "${CLEANUP_CHECKPOINTS}" = "true" ] && [ -d "$OUTPUT_DIR" ]; then
    for d in "$OUTPUT_DIR"/checkpoint-*; do
        [ -d "$d" ] && [ "$d" != "$CHECKPOINT_TO_UPLOAD" ] && rm -rf "$d"
    done
    echo "Cleaned old checkpoints"
fi

echo "=========================================="
echo "Fine-tuning workflow complete."
echo "=========================================="
