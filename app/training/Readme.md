# 🎯 Whisper Model Fine-tuning & Evaluation

This guide covers fine-tuning Whisper models using LoRA (Low-Rank Adaptation) and evaluating their performance on the Mozilla Common Voice dataset.

## 📋 Quick Overview

- **Fine-tuning**: LoRA-based training on Mozilla Common Voice 17.0
- **Models**: Support for `medium` and `large-v2` Whisper models
- **Languages**: Configurable (default: Bengali `bn`)
- **Evaluation**: WER/CER metrics with automatic comparison
- **Resume**: Auto-resume from checkpoints or merged models

## 🚀 Quick Start

### 0. Git clone repository
git clone -b main https://gitlab.com/shobdo.ai/api.shobdo.ai.git
cd api.shobdo.ai

### 1. Install all dependencies
pip install -r requirements.txt
pip install -r requirements-gpu.txt

### 2. Environment Setup
```bash
# Set training environment variables
export TRAINING_TARGET__MODEL_NAME="medium"  # or "large-v2"
export LANGUAGE="bn"                          # language code
export TASK="transcribe"                      # or "translate"
export HUGGINGFACE_TOKEN="your_hf_token"     # for dataset access
```

### 3.Download models
```bash
# python -m app.utils.model.model_download
python -m app.utils.model.model_download_huggingface
```

### 4. Download datasets for evaluation
```bash
python -m app.utils.dataset.dataset_download
```

### 5. Start Fine-tuning
```bash
# Run fine-tuning (auto-downloads dataset)
# python -m app.training.finetuning
torchrun --nproc_per_node 2 -m app.training.finetuning
```

### 6. Evaluate Models
```bash
# Evaluate base models
bash app/run_evaluation.sh

# Evaluate fine-tuned models
bash app/run_evaluation_finetuned.sh
```

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `TRAINING_TARGET__MODEL_NAME` | `large-v2` | Model to fine-tune (`medium`, `large-v2`) |
| `LANGUAGE` | `bn` | Target language code |
| `TASK` | `transcribe` | Task type (`transcribe`, `translate`) |
| `HF_DATASET` | `mozilla-foundation/common_voice_17_0` | Hugging Face dataset |
| `BATCH` | `4` | Training batch size per device |
| `GRAD_ACC` | `2` | Gradient accumulation steps |
| `EVAL_STEPS` | `500` | Evaluation frequency |
| `SAVE_STEPS` | `500` | Checkpoint save frequency |

### LoRA Configuration

Models use optimized LoRA settings:

| Model | LoRA Rank | Alpha | Dropout | Learning Rate | Epochs |
|-------|-----------|-------|---------|---------------|--------|
| medium | 16 | 32 | 0.1 | 1e-4 | 6 |
| large-v2 | 32 | 64 | 0.1 | 5e-5 | 5 |

## 📁 File Structure

```
app/training/
├── finetuning.py           # Main fine-tuning script
├── evaluation.py           # Full evaluation pipeline
├── evaluation_mini.py      # Quick evaluation script
└── Readme.md              # This file

tmp/
├── datasets/              # Cached preprocessed datasets
├── models/               # Fine-tuned model outputs
└── evaluation_results/   # Evaluation metrics and logs
```

## 🔧 Advanced Usage

### Custom Dataset Configuration
```bash
# Use different dataset split sizes
export TRAIN_SPLIT_SIZE=1000    # Limit training samples
export EVAL_SPLIT_SIZE=500      # Limit evaluation samples

# Custom target sample rate
export TARGET_SR=16000          # Audio sample rate
```

### Training Optimization
```bash
# Enable gradient checkpointing (saves memory)
export GRAD_CHKPT=1

# Enable hourly checkpoints
export HOURLY_CKPT=1

# Use wider LoRA modules (more parameters)
export LORA_WIDE=1
```

### Evaluation Options
```bash
# Quick evaluation on subset
python -m app.training.evaluation_mini \
  --model_dir tmp/models/whisper-medium-finetuned \
  --language bn \
  --max_samples 100

# Full evaluation with specific model
nohup vllm serve tmp/models/whisper-medium --port 8001 --tensor-parallel-size 1 > vllm_medium.log 2>&1 &
env EVALUATION_MODEL_SIZES=medium-finetuned \
  python -m app.training.evaluation
```

## 📊 Understanding Results

### Training Metrics
- **WER (Word Error Rate)**: Lower is better (0.0 = perfect)
- **CER (Character Error Rate)**: Lower is better (0.0 = perfect)
- **Loss**: Training loss should decrease over time

### Evaluation Output
```
===== Evaluation Results =====
Count: 1000
WER:   0.234567
CER:   0.123456
Time:  45.67s
```

### Sample Predictions
During evaluation, you'll see reference vs hypothesis pairs:
```
----- Sample prediction -----
[ref] আমি বাংলায় কথা বলি
[hyp] আমি বাংলায় কথা বলি
```

## 🔄 Resume Training

The system automatically resumes from:
1. **Latest LoRA checkpoint** in output directory
2. **Merged full model** if available
3. **Fresh training** if no checkpoints found

## 🚨 Troubleshooting

### Common Issues

**Out of Memory**
```bash
# Reduce batch size
export BATCH=2
export GRAD_ACC=4

# Enable gradient checkpointing
export GRAD_CHKPT=1
```

**Dataset Download Fails**
```bash
# Check Hugging Face token
export HUGGINGFACE_TOKEN="your_valid_token"

# Clear cache and retry
rm -rf tmp/datasets/cv17-*
```

**Evaluation Server Issues**
```bash
# Check VLLM server status
curl http://localhost:8001/health

# Restart servers
pkill -f "vllm serve"
bash app/run_evaluation.sh
```

## 📈 Performance Tips

1. **Use appropriate batch size** for your GPU memory
2. **Enable gradient checkpointing** for large models
3. **Monitor WER/CER** during training for early stopping
4. **Use evaluation scripts** to compare base vs fine-tuned models
5. **Cache datasets** are automatically managed for faster restarts

## 🎯 Next Steps

After fine-tuning:
1. **Compare metrics** between base and fine-tuned models
2. **Deploy fine-tuned model** by updating VLLM server configuration
3. **Test with real audio** using the transcription API
4. **Monitor performance** in production environment

---