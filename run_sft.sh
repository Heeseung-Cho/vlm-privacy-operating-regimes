set -x

MODEL=${MODEL}

CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model ${MODEL} \
    --model_name ${MODEL} \
    --train_type lora \
    --dataset annotations/vispr_train.jsonl \
    --val_dataset annotations/vispr_val.jsonl \
    --torch_dtype bfloat16 \
    --max_step 2000 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-5 \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --gradient_accumulation_steps 8 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 5 \
    --logging_steps 100 \
    --max_length 4096 \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --output_dir checkpoint/${MODEL} \
    --truncation_strategy right \
    --max_pixels 448 \
    --load_best_model_at_end true \
    --eval_strategy steps \
    --use_hf true \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --save_only_model false \
    --report_to wandb \
    --run_name ${MODEL} \
    --early_stop_interval 5
