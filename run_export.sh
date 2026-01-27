CUDA_VISIBLE_DEVICES=0 \
swift export \
    --adapters checkpoint/HF_models/checkpoint-NN \
    --merge_lora True \
    --output_dir checkpoint/YourModel \
    --use_hf True