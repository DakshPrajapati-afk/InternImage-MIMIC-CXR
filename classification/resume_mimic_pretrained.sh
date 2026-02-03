#!/bin/bash
set -e

# =========================================
# Resume InternImage-B Training from Checkpoint
# Resumes from: output/mimic_internimage_b_pretrained/internimage_b_mimic_224_pretrained/ckpt_epoch_best.pth
# Current progress: Epoch 6, Mean AUC: 74.44%
# =========================================

WORK_DIR="/home/dpraja12/InternImage/InternImage/classification"
cd $WORK_DIR

# Activate environment
source internimage-env/bin/activate

# Load CUDA module
module load cuda-11.3.1-gcc-12.1.0

# Set library path for PyTorch and DCNv3
export LD_LIBRARY_PATH=${WORK_DIR}/internimage-env/lib64/python3.9/site-packages/torch/lib:$LD_LIBRARY_PATH

# Configuration
CONFIG="configs/internimage_b_mimic_224_pretrained.yaml"
OUTPUT_DIR="output/mimic_internimage_b_pretrained"
RESUME_CHECKPOINT="output/mimic_internimage_b_pretrained/internimage_b_mimic_224_pretrained/ckpt_epoch_best.pth"
NUM_GPUS=2
BATCH_SIZE=32  # Small batch for 32GB system RAM limit

# Create output directory
mkdir -p $OUTPUT_DIR

# Distributed training settings
export MASTER_ADDR=localhost
export MASTER_PORT=29506
export WORLD_SIZE=$NUM_GPUS

echo "========================================="
echo "Resuming InternImage-B Training"
echo "  Resume from: $RESUME_CHECKPOINT"
echo "  Last epoch: 8"
echo "  GPUs: $NUM_GPUS"
echo "  Batch per GPU: $BATCH_SIZE"
echo "  Effective batch: $((BATCH_SIZE * NUM_GPUS))"
echo "  Total epochs: 200"
echo "  FIX: Validation outputs moved to CPU to avoid OOM"
echo "========================================="

# Kill any existing training processes
pkill -f "main.py --cfg configs/internimage_b" || true
sleep 2

# Resume training with torchrun
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    main.py \
    --cfg $CONFIG \
    --batch-size $BATCH_SIZE \
    --output $OUTPUT_DIR \
    --tag mimic_pretrained \
    --resume "$RESUME_CHECKPOINT" \
    2>&1 | tee ${OUTPUT_DIR}/training_log_resume_$(date +%Y%m%d_%H%M%S).log

echo "Training completed or stopped!"
