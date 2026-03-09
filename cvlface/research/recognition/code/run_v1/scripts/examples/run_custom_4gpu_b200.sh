#!/bin/bash
# =============================================================================
# ViT-Base + AdaFace training on custom dataset (62M images, 5.3M classes)
# Hardware: 4x NVIDIA B200 (192GB HBM3e each)
# =============================================================================
#
# Prerequisites:
#   1. Set DATA_ROOT to the directory containing your .rec dataset files
#      export DATA_ROOT=/path/to/your/data
#   2. Run from the run_v1 directory:
#      cd cvlface/research/recognition/code/run_v1
#      bash scripts/examples/run_custom_4gpu_b200.sh
#
# Scaling notes:
#   - partial_fc shards the 5.3M class weights across 4 GPUs (~1.35M each),
#     quartering per-GPU classifier memory
#   - Effective batch size is 2048, lr scaled by sqrt(4)=2x from base
#   - 4 GPUs on same node: NVLink provides fast inter-GPU communication
#   - Training wall-clock is ~4x faster than 1-GPU (near-linear scaling)
#
# Expected: ~30K steps/epoch, total ~725K steps
# Effective batch size: 2048 (512 per GPU × 4)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

CUDA_VISIBLE_DEVICES=0,1,2,3 lightning run model \
    --strategy=ddp \
    --devices=4 \
    --precision="bf16-mixed" \
    train.py \
      trainers.prefix=vit_base_custom62M_adaface_b200_4gpu \
      trainers.num_gpu=4 \
      trainers.batch_size=512 \
      trainers.gradient_acc=1 \
      trainers.num_workers=8 \
      trainers.precision='bf16-mixed' \
      trainers.float32_matmul_precision='high' \
      trainers.using_wandb=False \
      trainers.skip_final_eval=False \
      dataset=configs/custom.yaml \
      data_augs=configs/gridsample_v1.yaml \
      models=vit/configs/v1_base.yaml \
      pipelines=configs/train_model_cls.yaml \
      evaluations=configs/base.yaml \
      evaluations.eval_every_n_epochs=3 \
      classifiers=configs/partial_fc_sample10.yaml \
      optims=configs/cosine_b200.yaml \
      optims.lr=0.0002 \
      losses=configs/adaface.yaml
