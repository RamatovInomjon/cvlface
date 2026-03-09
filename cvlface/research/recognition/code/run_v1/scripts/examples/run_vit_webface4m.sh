
LIGHTING_TESTING=1 CUDA_VISIBLE_DEVICES=0 lightning run model \
    --strategy=ddp \
    --devices=1 \
    --precision="32-true" \
      train.py trainers.prefix=vit_base_WF4M_adaface \
      trainers.num_gpu=1 \
      trainers.batch_size=256 \
      trainers.gradient_acc=1 \
      trainers.num_workers=8 \
      trainers.precision='32-true' \
      trainers.float32_matmul_precision='high' \
      dataset=configs/casia.yaml \
      data_augs=configs/gridsample_v1.yaml \
      models=vit/configs/v1_base.yaml \
      pipelines=configs/train_model_cls.yaml \
      evaluations=configs/quick.yaml \
      classifiers=configs/fc.yaml \
      optims=configs/step_sgd.yaml \
      losses=configs/adaface.yaml \
      trainers.skip_final_eval=False