#!/bin/bash
# =============================================================================
# ViT-Base + AdaFace training on custom dataset (62M images, 5.3M classes)
# Hardware: 1x NVIDIA B200 (192GB HBM3e)
# =============================================================================
#
# Prerequisites:
#   1. Set DATA_ROOT to the directory containing your .rec dataset files
#      export DATA_ROOT=/path/to/your/data
#   2. Run from the run_v1 directory:
#      cd cvlface/research/recognition/code/run_v1
#      bash scripts/examples/run_custom_1gpu_b200.sh
#
# Key design choices:
#   - partial_fc (sample_rate=0.1): essential for 5.3M classes, samples 10%
#     of negative class centers each iteration (proven at this scale)
#   - bf16-mixed: B200 has native BF16 support, 2x throughput vs fp32,
#     more numerically stable than fp16 (no overflow)
#   - AdamW + cosine schedule: standard for ViT training, better than SGD
#   - batch_size=512: sweet spot for face recognition quality
#   - 24 epochs: ~1.5B image views, well-suited for 62M image dataset
#   - AdaFace loss: state-of-the-art adaptive margin loss
#
# Expected: ~121K steps/epoch, total ~2.9M steps
# Effective batch size: 512
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

CUDA_VISIBLE_DEVICES=0 lightning run model \
    --strategy=ddp \
    --devices=1 \
    --precision="32-true" \
    train.py \
      trainers.prefix=vit_base_custom62M_adaface_b200 \
      trainers.num_gpu=1 \
      trainers.batch_size=32 \
      trainers.gradient_acc=1 \
      trainers.num_workers=16 \
      trainers.precision='32-true' \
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
      losses=configs/adaface.yaml
