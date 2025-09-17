# 🎤 Whisper Fine-tuning with Common Voice 17.0

Integrated fine-tuning solution for Whisper models using Mozilla's Common Voice 17.0 dataset, designed to work seamlessly with the Shobdo.ai vLLM transcription service.

## 🌟 Features

- **Integrated with Shobdo.ai**: Uses existing downloaded models and project structure
- **vLLM Compatible**: Fine-tuned models work with existing transcription service
- **LoRA Fine-tuning**: Parameter-efficient training with Low-Rank Adaptation
- **Multi-language Support**: Train on multiple languages from Common Voice 17.0
- **Memory Optimized**: Gradient checkpointing and mixed precision training
- **Professional Logging**: Comprehensive logging and progress tracking
- **Easy to Use**: Single file solution with minimal configuration

## 📋 Quick Start

### 1. Install Dependencies

```bash
# Install required packages for training
pip install datasets evaluate peft librosa jiwer sacrebleu
```

### 2. Basic Training

```bash
# Train with default settings (medium model, 4 languages)
python -m app.training.retrain

# Or run directly
cd app/training && python retrain.py
```

### 3. Custom Training

Edit the configuration in `retrain.py`:

```python
# Change base model (must exist in VLLM_CONFIG)
config.base_model_name = "large-v2"  # or "medium", "tiny", etc.

# Change languages
config.language_codes = ["en", "es", "fr"]

# Adjust training parameters
config.num_train_epochs = 3
config.per_device_train_batch_size = 8
```

## 🔧 Configuration

### Available Models

The training uses models already downloaded in your project:

```python
# Available models (from VLLM_CONFIG)
"medium"    # tmp/models/whisper-medium
"large-v2"  # tmp/models/whisper-large-v2
# Add more models to VLLM_CONFIG as needed
```

### Training Configuration

Edit the `TrainingConfig` class in `retrain.py`:

```python
@dataclass
class TrainingConfig:
    # Model selection
    base_model_name: str = "medium"  # Key from VLLM_CONFIG

    # Dataset configuration
    language_codes: List[str] = ["en", "es", "fr", "de"]
    max_samples_per_language: int = 5000

    # Training parameters
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 4
    learning_rate: float = 1e-4

    # LoRA settings
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
```

## 🎯 Model Integration

### Project Structure

```
tmp/models/
├── whisper-medium/          # Base model (from VLLM_CONFIG)
├── whisper-large-v2/        # Base model (from VLLM_CONFIG)
└── whisper-medium-finetuned/  # Output after training
```

### Integration with vLLM Service

After training, your fine-tuned model can be used with the existing transcription service:

1. **Update VLLM_CONFIG** in `app/core/config.py`:
```python
VLLM_CONFIG = {
    "medium": VLLMModelConfig(
        model_path=f"{MODEL_DIR}/whisper-medium",
        vllm_server=VLLMServerConfig(port=8001, gpu_ids=[0])
    ),
    "medium-finetuned": VLLMModelConfig(
        model_path=f"{MODEL_DIR}/whisper-medium-finetuned",
        vllm_server=VLLMServerConfig(port=8003, gpu_ids=[0])
    ),
}
```

2. **Use in transcription service**:
```python
# The fine-tuned model will be available automatically
service = TranscriptionService()
result = service.transcribe_audio(audio_data, model="medium-finetuned")
```

## 🌍 Language Support

### Supported Languages
Common Voice 17.0 supports 124 languages. Popular choices:

```python
# High-resource languages (recommended)
["en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh"]

# Medium-resource languages
["ar", "tr", "pl", "nl", "sv", "da", "no", "fi"]

# Low-resource languages
["hi", "bn", "ta", "te", "ur", "th", "vi", "he", "cs", "hu"]
```

## 🚀 Training Process

The training pipeline automatically:

1. **Loads Common Voice 17.0** for specified languages
2. **Filters data** based on quality (upvotes, audio length, text quality)
3. **Preprocesses audio** (16kHz resampling, feature extraction)
4. **Applies LoRA** for efficient fine-tuning
5. **Trains with mixed precision** (FP16) for speed
6. **Evaluates with WER/BLEU** metrics
7. **Saves best model** for deployment

### Expected Training Time
- **Medium model + 4 languages**: 2-4 hours on RTX 4090
- **Large-v2 model + 4 languages**: 4-8 hours on RTX 4090
- **Memory usage**: 8-16GB VRAM depending on batch size

## 📊 Monitoring & Evaluation

### Metrics Tracked
- **WER (Word Error Rate)**: Primary metric for speech recognition
- **BLEU Score**: Text similarity metric
- **Training Loss**: Model convergence indicator

### Training Logs
- Logs saved to `{output_dir}/training.log`
- Console output with progress bars
- Automatic checkpoint management

## 🧪 Testing Your Model

### Using Existing Evaluation System

Your project already has a comprehensive evaluation system in `app/training/evaluation.py`. After training, test your model:

```bash
# Update the model path in evaluation.py to point to your fine-tuned model
# Then run the existing evaluation
python -m app.training.evaluation
```

### Quick Test with Transcription Service

```python
from app.services.transcription_service import TranscriptionService

# After adding your model to VLLM_CONFIG
service = TranscriptionService()
result = service.transcribe_audio(audio_data, model="medium-finetuned")
print(result)
```

## 💾 Memory Optimization

### For Limited GPU Memory (8GB)

```python
# Edit in retrain.py
config.per_device_train_batch_size = 2
config.gradient_accumulation_steps = 8  # Effective batch size = 16
config.gradient_checkpointing = True
config.fp16 = True
config.use_lora = True
config.lora_r = 8  # Smaller rank
```

### For High-Memory GPUs (24GB+)

```python
# Edit in retrain.py
config.per_device_train_batch_size = 8
config.gradient_accumulation_steps = 2
config.gradient_checkpointing = False
config.fp16 = True
config.lora_r = 32  # Larger rank for better quality
```

## 🔧 Troubleshooting

### Common Issues

#### Out of Memory (OOM)
```python
# Reduce batch size in retrain.py
config.per_device_train_batch_size = 2
config.gradient_accumulation_steps = 8
config.gradient_checkpointing = True
```

#### Dataset Loading Issues
```bash
# Ensure internet connection and HuggingFace access
huggingface-cli login
```

#### Model Not Found
```python
# Check available models in VLLM_CONFIG
print(list(VLLM_CONFIG.keys()))
# Use one of the available models
config.base_model_name = "medium"  # or "large-v2"
```

### Performance Tips

1. **Use SSD storage** for faster data loading
2. **Monitor GPU utilization** with `nvidia-smi`
3. **Start with fewer languages** for faster iteration
4. **Use LoRA** for memory efficiency

## 📁 Output Structure

```
tmp/models/whisper-medium-finetuned/
├── config.json                 # Model configuration
├── pytorch_model.bin           # Model weights (or adapter weights if LoRA)
├── preprocessor_config.json    # Audio processor config
├── tokenizer.json             # Tokenizer
├── training_args.bin          # Training arguments
├── trainer_state.json         # Training state
└── training.log               # Training logs
```

## 🎯 Next Steps

1. **Add to VLLM_CONFIG** for production use
2. **Test with evaluation system** using existing tools
3. **Deploy with transcription service**
4. **Monitor performance** on real data
5. **Iterate and improve** based on results

## 📞 Support

- **Code Issues**: Check logs in `{output_dir}/training.log`
- **Memory Issues**: Reduce batch size and enable optimizations
- **Quality Issues**: Increase training epochs or model size
- **Integration**: Update VLLM_CONFIG and restart services

---

**Ready to fine-tune! 🎤➡️📝**
