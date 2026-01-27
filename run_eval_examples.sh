#!/bin/bash

# Zero-shot evaluation with P1 prompt
CUDA_VISIBLE_DEVICES=0 \
python -m scripts.run_privacy_analysis_experiment \
    --dataset_name vispr \
    --dataset_path data/vispr \
    --model_name qwen \
    --model_path Qwen/Qwen3-VL-4B-Instruct \
    --decoding_mode deterministic

# Fine-tuned model evaluation
CUDA_VISIBLE_DEVICES=0 \
python -m scripts.run_privacy_analysis_experiment \
    --dataset_name vispr \
    --dataset_path data/vispr \
    --model_name qwen \
    --model_path checkpoint/Qwen3-VL-4B-Instruct-merged \
    --decoding_mode deterministic

# Context-aware prompt (P2)
CUDA_VISIBLE_DEVICES=0 \
python -m scripts.run_privacy_analysis_experiment \
    --dataset_name vispr \
    --dataset_path data/vispr \
    --model_name qwen \
    --model_path Qwen/Qwen3-VL-4B-Instruct \
    --prompt prompts/context_prompt.txt \
    --decoding_mode deterministic

# Cross-dataset evaluation (PrivacyAlert)
CUDA_VISIBLE_DEVICES=0 \
python -m scripts.run_privacy_analysis_experiment \
    --dataset_name privalert \
    --dataset_path data/privalert \
    --model_name qwen \
    --model_path checkpoint/Qwen3-VL-4B-Instruct-merged \
    --decoding_mode deterministic

# Zero-shot stochastic evaluation with P1 prompt
CUDA_VISIBLE_DEVICES=0 \
python -m scripts.run_privacy_analysis_experiment \
    --dataset_name vispr \
    --dataset_path data/vispr \
    --model_name qwen \
    --model_path Qwen/Qwen3-VL-4B-Instruct \
    --decoding_mode stochastic \
    --seed 40