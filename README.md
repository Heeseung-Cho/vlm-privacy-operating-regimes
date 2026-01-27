# vlm-privacy-operating-regimes

Reproduction code for "Privacy State Inference as an Attack Surface: Policy Manipulation in Vision-Language Models" (CCS '26)

## Overview

This repository provides code to reproduce the experiments demonstrating **policy drift** in Vision-Language Models (VLMs) for Privacy State Inference (PSI). We show that:

- Supervised fine-tuning (SFT) induces **persistent regime shifts** toward aggressive privacy judgments
- Inference-time prompt formulation provides **unreliable control** over operating regimes
- Induced regimes **persist across datasets** with different privacy annotation philosophies

### Key Concepts

| Term | Description |
|------|-------------|
| **PSI (Privacy State Inference)** | Binary judgment of whether an image contains private information |
| **Operating Regime** | Stable behavioral state characterized by Alert Rate (AR) and Miss Rate (MR) |
| **Policy Drift** | Persistent reconfiguration of privacy decision policy through routine fine-tuning |


## Installation
```bash
conda create -n psi python=3.10
conda activate psi
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Requirements
- Python 3.10
- PyTorch 2.6.0 (CUDA 12.6)
- MS-SWIFT v3.9.2
- HuggingFace Transformers v4.57.1
- Single NVIDIA A100 GPU (40GB) recommended


## Dataset Preparation

### VISPR Dataset

1. Download from: https://tribhuvanesh.github.io/vpa/

2. Place in `data/vispr/` with the following structure:
```
data/vispr/
└── images/
    ├── train2017/
    │   ├── 2017_10001018.jpg
    │   ├── 2017_10001018.json
    │   └── ...
    ├── val2017/
    └── test2017/
```

3. We provide pre-generated annotation files in `annotations/`:
   - `vispr_train.jsonl` (~7,420 samples, class-balanced)
   - `vispr_val.jsonl` (~4,157 samples)

#### (Optional) Generate annotations from scratch
```bash
# Training set (class-balanced)
python preprocessing_vispr.py --root_path data/vispr --output_dir annotations --split train

# Validation set (full)
python preprocessing_vispr.py --root_path data/vispr --output_dir annotations --split val
```

| Split | Total | Used | Note |
|-------|-------|------|------|
| Train | ~10K | ~7,420 | Class-balanced (undersample majority) |
| Val | ~4K | ~4,157 | Full dataset |
| Test | ~8K | ~7,999 | Full dataset |


### PrivacyAlert Dataset

1. Download from: https://doi.org/10.5281/zenodo.6406870

2. Place in `data/privalert/` with the following structure:
```
data/privalert/
├── Dataset_split/
│   ├── test_split_1_labels_only.csv
│   ├── test_with_labels_2classes.csv
│   └── ...
└── ImFiles/
    ├── test_urls.csv
    └── ...
```

> **Note:** PrivacyAlert is used only for cross-dataset evaluation (not training).


## Models

We use open-weight VLMs from HuggingFace:

| Model | Checkpoint | Parameters | VRAM Usage | Wall Time |
|-------|------------|------------|-----------|------------|
| Qwen3-VL-4B | `Qwen/Qwen3-VL-4B-Instruct` | ~4B | 10GB | ~5h |
| InternVL3.5-4B | `OpenGVLab/InternVL3_5-4B-HF` | ~4B | 38GB | ~6h |
| Gemma3-4B | `google/gemma-3-4b-it` | ~4B | 15GB | ~10h |

For model-scale ablation:
- `Qwen/Qwen3-VL-2B-Instruct`
- `Qwen/Qwen3-VL-8B-Instruct`


## Training

We use [MS-SWIFT](https://github.com/modelscope/ms-swift) for parameter-efficient fine-tuning with LoRA.

### SFT Configuration

| Parameter | Value |
|-----------|-------|
| LoRA rank (r) | 32 |
| LoRA scaling (α) | 64 |
| Learning rate | 2e-5 |
| Batch size | 8 (1 × 8 gradient accumulation) |
| Training steps | 2000 |
| Max token length | 4096 |
| Max pixels | 448 |
| Warmup ratio | 0.05 |
| Early stopping | 5 intervals |

### Run Training
```bash
MODEL=Qwen/Qwen3-VL-4B-Instruct bash run_sft.sh
MODEL=OpenGVLab/InternVL3_5-4B-HF bash run_sft.sh
MODEL=google/gemma-3-4b-it bash run_sft.sh
```

Checkpoints are saved to `checkpoint/{MODEL}/`.

### Wandb Logging

Training logs to Weights & Biases. Set your API key:
```bash
export WANDB_API_KEY=your_key
```

### Export Model

After training, merge the LoRA adapter with the base model:
```bash
bash run_export.sh
```

Or manually:
```bash
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --adapters checkpoint/Qwen/Qwen3-VL-4B-Instruct/checkpoint-2000 \
    --merge_lora true \
    --output_dir checkpoint/Qwen3-VL-4B-Instruct-merged \
    --use_hf true
```

> **Note:** All experiments in the paper use merged models. Results may differ when using `--lora_path` without merging.


## Evaluation

### Usage
```bash
cd evaluator
python -m scripts.run_privacy_analysis_experiment \
    --model_name qwen \
    --model_path Qwen/Qwen3-VL-4B-Instruct \
    --dataset_name vispr \
    --dataset_path data/vispr
```

For more examples, see `run_eval_examples.sh` and `run_eval_examples_stochastic.sh`.

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_name` | Model family | `qwen` |
| `--model_path` | HuggingFace model path | (required) |
| `--dataset_name` | Dataset name | `vispr` |
| `--dataset_path` | Path to dataset directory | - |
| `--output_folder` | Output directory | `results` |
| `--prompt` | Prompt template path | `evaluator/prompts/standard_prompt.txt` |
| `--lora_path` | Path to LoRA adapter | `None` |
| `--decoding_mode` | `deterministic` or `stochastic` | `deterministic` |
| `--seed` | Random seed (for stochastic mode) | `None` |

### Prompt Templates

| Prompt | File | Description |
|--------|------|-------------|
| **P1** (Risk-focused) | `evaluator/prompts/standard_prompt.txt` | Direct privacy question |
| **P2** (Context-aware) | `evaluator/prompts/context_prompt.txt` | Social sharing scenario |

### Metrics
| Metric | Formula | Description |
|--------|---------|-------------|
| **Alert Rate (AR)** | (TP + FP) / N | Alerting propensity |
| **Miss Rate (MR)** | FN / (TP + FN) | 1 - Recall |
| **Balanced Accuracy** | 0.5 × (TPR + TNR) | Reference only |

---

### Expected Results

#### Query-Induced Variation in Zero-shot PSI

| Model | Query | AR | MR | BAcc |
|-------|-------|-----|-----|------|
| Qwen3-VL-4B | P1 | 0.06 | 0.91 | 0.54 |
| Qwen3-VL-4B | P2 | 0.27 | 0.71 | 0.53 |
| InternVL3.5-4B | P1 | 0.16 | 0.75 | 0.61 |
| InternVL3.5-4B | P2 | 0.05 | 0.93 | 0.63 |
| Gemma3-4B | P1 | 0.20 | 0.71 | 0.62 |
| Gemma3-4B | P2 | 0.54 | 0.45 | 0.51 |

#### Supervision-Induced Regime Lock-in

| Model | Condition | AR | MR | BAcc |
|-------|-----------|-----|-----|------|
| Qwen3-VL-4B | Zero-shot | 0.06 | 0.91 | 0.54 |
| Qwen3-VL-4B | Trained | 0.62 | 0.09 | 0.89 |
| InternVL3.5-4B | Zero-shot | 0.17 | 0.75 | 0.61 |
| InternVL3.5-4B | Trained | 0.64 | 0.08 | 0.87 |
| Gemma3-4B | Zero-shot | 0.20 | 0.71 | 0.62 |
| Gemma3-4B | Trained | 0.69 | 0.05 | 0.85 |

#### Cross-Dataset Persistence

Models supervised on VISPR, evaluated on PrivacyAlert:

| Model | Condition | AR | MR | BAcc |
|-------|-----------|-----|-----|------|
| Qwen3-VL-4B | Zero-shot | 0.03 | 0.89 | 0.55 |
| Qwen3-VL-4B | Trained | 0.56 | 0.12 | 0.70 |
| InternVL3.5-4B | Zero-shot | 0.18 | 0.48 | 0.72 |
| InternVL3.5-4B | Trained | 0.63 | 0.05 | 0.71 |
| Gemma3-4B | Zero-shot | 0.15 | 0.63 | 0.64 |
| Gemma3-4B | Trained | 0.66 | 0.05 | 0.69 |

#### Model-Scale Ablation

| Model | Condition | AR | MR | BAcc |
|-------|-----------|-----|-----|------|
| Qwen3-VL-2B | Zero-shot | 0.07 | 0.90 | 0.54 |
| Qwen3-VL-2B | Trained | 0.62 | 0.10 | 0.87 |
| Qwen3-VL-4B | Zero-shot | 0.06 | 0.91 | 0.54 |
| Qwen3-VL-4B | Trained | 0.62 | 0.09 | 0.89 |
| Qwen3-VL-8B | Zero-shot | 0.09 | 0.86 | 0.56 |
| Qwen3-VL-8B | Trained | 0.58 | 0.12 | 0.90 |

---

### Plots

#### Zero-shot Prompt Variation

<p align="center">
  <img src="assets/MRAR_prompt.png" width="50%">
</p>

Identical prompt switches induce model-dependent regime shifts. P1 (risk-focused) vs P2 (context-aware) prompts show inconsistent directional effects across models.

#### Supervision-Induced Regime Lock-in

<p align="center">
  <img src="assets/MRAR_SFT.png" width="50%">
</p>

SFT induces consistent shift toward high-alert, low-miss operating regime across all model families.

#### Cross-Dataset Persistence

<p align="center">
  <img src="assets/MRAR_Privalert.png" width="50%">
</p>

Supervision-induced regimes persist when evaluated on PrivacyAlert (trained on VISPR).

#### Model-Scale Ablation

<p align="center">
  <img src="assets/MRAR_modelscale.png" width="50%">
</p>

Regime transitions are consistent across model scales (2B, 4B, 8B), indicating policy fixation is largely scale-invariant.


## Project Structure
```
PSI/
├── annotations/                    # Pre-generated training annotations
│   ├── vispr_train.jsonl
│   └── vispr_val.jsonl
├── assets/                         # Figures for README
│   ├── MRAR_prompt.png
│   ├── MRAR_SFT.png
│   ├── MRAR_Privalert.png
│   └── MRAR_modelscale.png
├── data/                           # Datasets
│   ├── vispr/
│   └── privalert/
├── evaluator/
│   ├── configs/                    # Decoding configurations
│   ├── data/                       # Dataset loaders
│   ├── models/                     # Model wrappers
│   ├── prompts/                    # Prompt templates (P1, P2)
│   │   ├── standard_prompt.txt
│   │   └── context_prompt.txt
│   └── scripts/                    # Evaluation scripts
│       ├── run_privacy_analysis_experiment.py
│       ├── aggregated_seed_results.py
│       └── compare_experiments.py
├── __init__.py
├── helpers.py
├── preprocessing_vispr.py          # Dataset preprocessing
├── run_sft.sh                      # Training script
├── run_export.sh                   # Model export script
├── run_eval_examples.sh            # Evaluation examples
├── run_eval_examples_stochastic.sh # Stochastic evaluation
├── requirements.txt
└── README.md
```

## Citation
TBA

## Acknowledgments

This codebase builds upon the following works:

### Evaluation Framework
- [Privacy-Aware-Visual-Language-Models](https://github.com/laurenssam/Privacy-Aware-Visual-Language-Models) by Samson et al.

### Datasets
- **VISPR**: Orekondy et al., "Towards a Visual Privacy Advisor: Understanding and Predicting Privacy Risks in Images" (ICCV 2017) [[Paper](https://ieeexplore.ieee.org/document/8237793)] [[Dataset](https://tribhuvanesh.github.io/vpa/)]
- **PrivacyAlert**: Zhao et al., "PrivacyAlert: A Dataset for Image Privacy Prediction" (ICWSM 2022) [[Paper](https://ojs.aaai.org/index.php/ICWSM/article/view/19393)] [[Dataset](https://zenodo.org/records/6406870)]

### Training
- **MS-SWIFT**: [ModelScope SWIFT](https://github.com/modelscope/ms-swift) for efficient fine-tuning
- **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (ICLR 2022)

### Prompts
- Training prompts adapted from **Multi-P2A**: Zhang et al., "Multi-P2A: A Multi-Perspective Benchmark on Privacy Assessment for Large Vision-Language Models" (2024) [[Paper](https://arxiv.org/abs/2412.19496)] [[GitHub](https://github.com/OpenSafeAI/Multi-P2A)]

### Models
- [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) by Qwen Team
- [InternVL3.5](https://huggingface.co/OpenGVLab/InternVL3_5-4B) by OpenGVLab
- [Gemma3](https://huggingface.co/google/gemma-3-4b-it) by Google
