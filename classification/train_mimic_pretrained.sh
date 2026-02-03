#!/bin/bash
#
# Training script using pretrained InternImage-S weights
# Faster training with smaller model
#

set -e

echo "========================================="
echo "InternImage-S MIMIC Training (Pretrained)"
echo "========================================="

# Configuration
WORK_DIR="/home/dpraja12/InternImage/InternImage/classification"
CONFIG="configs/internimage_s_mimic_224_pretrained.yaml"
OUTPUT_DIR="output/mimic_internimage_s_pretrained"
BATCH_SIZE=64
NUM_GPUS=1

# Change to working directory
cd $WORK_DIR
echo "Working directory: $(pwd)"

# Activate virtual environment
echo ""
echo "Activating Python environment..."
source internimage-env/bin/activate
echo "Python: $(which python)"

# Load CUDA module
echo ""
echo "Loading CUDA module..."
module load cuda-11.3.1-gcc-12.1.0

# Set library paths
echo ""
echo "Setting up library paths..."
export LD_LIBRARY_PATH=${WORK_DIR}/internimage-env/lib64/python3.9/site-packages/torch/lib:$LD_LIBRARY_PATH
export PYTHONPATH=${WORK_DIR}:$PYTHONPATH

# Check pretrained weights exist
PRETRAINED="/home/dpraja12/InternImage/InternImage/classification/pretrained/internimage_s_1k_224.pth"
if [ ! -f "$PRETRAINED" ]; then
    echo "ERROR: Pretrained weights not found at $PRETRAINED"
    exit 1
fi
echo ""
echo "Pretrained weights: $PRETRAINED"
ls -lh "$PRETRAINED"

# Check GPU
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

# Create output directory
mkdir -p $OUTPUT_DIR
echo ""
echo "Output directory: $OUTPUT_DIR"

# Set distributed training environment
export MASTER_ADDR=localhost
export MASTER_PORT=29503
export WORLD_SIZE=$NUM_GPUS

echo ""
echo "========================================="
echo "Training with PRETRAINED InternImage-S:"
echo "  Config: $CONFIG"
echo "  Pretrained: internimage_s_1k_224.pth"
echo "  Output: $OUTPUT_DIR"
echo "  GPUs: $NUM_GPUS"
echo "  Batch size per GPU: $BATCH_SIZE"
echo "  Effective batch size: $((BATCH_SIZE * NUM_GPUS))"
echo "  CPU cores: 12"
echo "  Epochs: 200"
echo "  Learning rate: 3.0e-4"
echo "  Model: InternImage-S [4,4,21,4] (50M params)"
echo "  EMA: Enabled (decay=0.9999)"
echo "  Drop path rate: 0.4"
echo "========================================="
echo ""

# Check available GPUs
echo "Checking available GPUs..."
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | head -n $NUM_GPUS
echo ""

# Launch training
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    main.py \
    --cfg $CONFIG \
    --batch-size $BATCH_SIZE \
    --output $OUTPUT_DIR \
    --tag mimic_pretrained_s \
    --pretrained "$PRETRAINED" \
    2>&1 | tee ${OUTPUT_DIR}/training_log_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "========================================="
echo "Training completed!"
echo "Logs saved to: ${OUTPUT_DIR}"
echo "========================================="