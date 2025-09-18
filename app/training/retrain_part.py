import os
import re
import glob
import time
import torch
import shutil
import numpy as np
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import load_dataset, Audio, DatasetDict
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, PeftModel

# =========================
# Config
# =========================
from app.config.config import VLLM_CONFIG
MODEL_PATHS = {name: cfg.model_path for name, cfg in VLLM_CONFIG.items()}

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_NAME = os.getenv("TRAINING_TARGET__MODEL_NAME", "large-v2")  # "medium" or "large-v2"
model_path = MODEL_PATHS[MODEL_NAME]
OUTPUT_DIR = os.path.join(PERSISTENT_DIR, "models", f"whisper-{MODEL_NAME}-finetuned")

TASK = os.getenv("TASK", "transcribe")   # "transcribe" or "translate"
LANGUAGE = os.getenv("LANGUAGE", "bn")
HF_DATASET = "mozilla-foundation/common_voice_17_0"
TARGET_SR = 16000

parameterConf = {
    "medium":   {"lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "last_k_decoder_layers": 4, "learning_rate": 1e-3, "num_epochs": 4},
    "large-v2": {"lora_r": 8, "lora_alpha": 32, "lora_dropout": 0.05, "last_k_decoder_layers": 2, "learning_rate": 7e-4, "num_epochs": 5},
}

# LoRA knobs
FREEZE_ENCODER = True
LORA_R = parameterConf[MODEL_NAME]["lora_r"]
LORA_ALPHA = parameterConf[MODEL_NAME]["lora_alpha"]
LORA_DROPOUT = parameterConf[MODEL_NAME]["lora_dropout"]
LAST_K_DECODER_LAYERS = parameterConf[MODEL_NAME]["last_k_decoder_layers"]
LEARNING_RATE = parameterConf[MODEL_NAME]["learning_rate"]
NUM_EPOCHS = parameterConf[MODEL_NAME]["num_epochs"]

# A robust target set for Whisper attention projections
TARGET_LORA_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj", "o_proj"]

print(f"Training {MODEL_NAME} started with:")
print(parameterConf[MODEL_NAME])
print("="*30)

try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass
torch.backends.cudnn.benchmark = True

# =========================
# Helpers
# =========================
def clean_text(text: str) -> str:
    text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"<.*?>", "", text)
    return " ".join(text.split())

def _frames_channels(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim == 2:
        h, w = x.shape
        if h <= 8 and w > 8:
            x = x.T
    else:
        x = x.reshape(-1, 1)
    return x.astype(np.float32, copy=False)

def _mix_to_mono(x_fc: np.ndarray) -> np.ndarray:
    if x_fc.ndim == 2 and x_fc.shape[1] > 1:
        return x_fc.mean(axis=1).astype(np.float32, copy=False)
    if x_fc.ndim == 2 and x_fc.shape[1] == 1:
        return x_fc[:, 0].astype(np.float32, copy=False)
    return x_fc.astype(np.float32, copy=False)

def _resample_linear_np(x: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if orig_sr == target_sr:
        return x
    n = x.shape[0]
    new_n = int(round(n * (target_sr / float(orig_sr))))
    if new_n <= 1 or n <= 1:
        return np.zeros(max(new_n, 1), dtype=np.float32)
    xp = np.arange(n, dtype=np.float64)
    x_new = np.linspace(0, n - 1, num=new_n, dtype=np.float64)
    return np.interp(x_new, xp, x).astype(np.float32, copy=False)

def _resample_with_pedalboard(x_fc: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    try:
        from pedalboard import Pedalboard, Resample
        board = Pedalboard([Resample(target_sr)])
        y_fc = board(x_fc.astype(np.float32, copy=False), sr)
        return y_fc.astype(np.float32, copy=False)
    except Exception:
        mono = _mix_to_mono(x_fc)
        mono_rs = _resample_linear_np(mono, sr, target_sr)
        return mono_rs[:, None]

def _mono_and_resample(arr: np.ndarray, sr: int) -> np.ndarray:
    x_fc = _frames_channels(arr)
    y_fc = _resample_with_pedalboard(x_fc, sr, TARGET_SR)
    y_mono = _mix_to_mono(y_fc)
    return y_mono

def _get_num_decoder_layers(model) -> int:
    n = getattr(model.config, "num_decoder_layers", None)
    if n is None:
        n = getattr(model.config, "decoder_layers", None)
    if n is None:
        max_idx = -1
        for nparam, _ in model.named_parameters():
            m = re.search(r"\.decoder\.layers\.(\d+)\.", nparam)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        if max_idx >= 0:
            n = max_idx + 1
    if n is None:
        raise RuntimeError("Could not determine number of decoder layers.")
    return int(n)

# =========================
# Dataset
# =========================
print(f"Loading Common Voice v17 for language: {LANGUAGE}")
raw_ds = load_dataset(HF_DATASET, LANGUAGE)
raw_ds = raw_ds.cast_column("audio", Audio(decode=False))
cols_to_keep = ["audio", "sentence"]
for split in list(raw_ds.keys()):
    raw_ds[split] = raw_ds[split].filter(lambda ex: ex.get("sentence") and ex["sentence"].strip() != "")
    raw_ds[split] = raw_ds[split].map(lambda ex: {"sentence": clean_text(ex["sentence"])})
    present = [c for c in cols_to_keep if c in raw_ds[split].column_names]
    raw_ds[split] = raw_ds[split].remove_columns([c for c in raw_ds[split].column_names if c not in present])
raw_ds = raw_ds.cast_column("audio", Audio(decode=True, mono=False))
dataset = DatasetDict({"train": raw_ds["train"], "test": raw_ds["test"]})
dataset["validation"] = raw_ds["validation"] if "validation" in raw_ds else raw_ds["test"]

# =========================
# Processor / Tokenizer
# =========================
def path_exists(p): return os.path.exists(p)

if path_exists(OUTPUT_DIR):
    try:
        feature_extractor = WhisperFeatureExtractor.from_pretrained(OUTPUT_DIR)
        tokenizer = WhisperTokenizer.from_pretrained(OUTPUT_DIR, language=LANGUAGE, task=TASK)
        processor = WhisperProcessor.from_pretrained(OUTPUT_DIR, language=LANGUAGE, task=TASK)
        print(f"[Load] Processor/Tokenizer loaded from {OUTPUT_DIR}")
    except Exception:
        feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
        tokenizer = WhisperTokenizer.from_pretrained(model_path, language=LANGUAGE, task=TASK)
        processor = WhisperProcessor.from_pretrained(model_path, language=LANGUAGE, task=TASK)
        print(f"[Load] Fallback to base processor/tokenizer from {model_path}")
else:
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
    tokenizer = WhisperTokenizer.from_pretrained(model_path, language=LANGUAGE, task=TASK)
    processor = WhisperProcessor.from_pretrained(model_path, language=LANGUAGE, task=TASK)
    print(f"[Load] Processor/Tokenizer from base {model_path}")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if processor.tokenizer.pad_token is None:
    processor.tokenizer.pad_token = processor.tokenizer.eos_token

# =========================
# Preprocessing
# =========================
def prepare_batch(batch):
    audio = batch["audio"]
    arr = np.asarray(audio["array"])
    sr = int(audio["sampling_rate"])
    arr16k = _mono_and_resample(arr, sr)
    batch["input_features"] = feature_extractor(arr16k, sampling_rate=TARGET_SR).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch

num_proc = min(8, os.cpu_count() or 1)
dataset = dataset.map(prepare_batch, remove_columns=dataset["train"].column_names, num_proc=num_proc)

@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: Any
    def __call__(self, features: List[Dict[str, Union[List[int], np.ndarray]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2Seq(processor)

# =========================
# Smart resume detection
# =========================
def latest_hf_checkpoint(dir_):
    ckpts = glob.glob(os.path.join(dir_, "checkpoint-*"))
    if not ckpts:
        return None
    def step_num(p):
        try: return int(os.path.basename(p).split("-")[-1])
        except Exception: return -1
    ckpts.sort(key=step_num)
    return ckpts[-1]

def has_lora_adapters(dir_):
    return any(os.path.exists(os.path.join(dir_, fn)) for fn in [
        "adapter_config.json", "adapter_model.bin", "adapter_model.safetensors"
    ])

def has_full_model(dir_):
    if not os.path.exists(os.path.join(dir_, "config.json")): return False
    return any(os.path.exists(os.path.join(dir_, fn)) for fn in [
        "pytorch_model.bin", "model.safetensors", "model.safetensors.index.json"
    ])

def build_base_whisper(from_path):
    m = WhisperForConditionalGeneration.from_pretrained(from_path)
    m.config.forced_decoder_ids = None
    m.config.suppress_tokens = []
    m.config.pad_token_id = tokenizer.pad_token_id
    try:
        m.generation_config.pad_token_id = tokenizer.pad_token_id
    except Exception:
        pass
    if FREEZE_ENCODER and hasattr(m, "model") and hasattr(m.model, "encoder"):
        for p in m.model.encoder.parameters():
            p.requires_grad = False
    return m

resume_ckpt = latest_hf_checkpoint(OUTPUT_DIR) if path_exists(OUTPUT_DIR) else None
adapters_present = has_lora_adapters(OUTPUT_DIR) if path_exists(OUTPUT_DIR) else False
full_model_present = has_full_model(OUTPUT_DIR) if path_exists(OUTPUT_DIR) else False

def make_lora_config():
    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_LORA_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none"
    )

def apply_last_k_gating(model):
    # freeze all, enable only last-K decoder LoRA params
    for p in model.parameters():
        p.requires_grad = False
    num_dec = _get_num_decoder_layers(model)
    layers_to_train = {num_dec - i - 1 for i in range(min(LAST_K_DECODER_LAYERS, num_dec))}
    for name, p in model.named_parameters():
        if "lora_" in name:
            enable = any(f".decoder.layers.{idx}." in name for idx in layers_to_train)
            if enable:
                p.requires_grad = True

# =========================
# Build model
# =========================
if resume_ckpt:
    print(f"[Resume] Exact resume from checkpoint → {resume_ckpt}")
    base_model = build_base_whisper(model_path)
    model = get_peft_model(base_model, make_lora_config())
    apply_last_k_gating(model)
elif adapters_present:
    print(f"[Resume] Weights-only resume from LoRA adapters in {OUTPUT_DIR}")
    base_model = build_base_whisper(model_path)
    model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
    apply_last_k_gating(model)
elif full_model_present:
    print(f"[Resume] Weights-only resume from merged full model in {OUTPUT_DIR}")
    base_model = build_base_whisper(OUTPUT_DIR)
    model = get_peft_model(base_model, make_lora_config())
    apply_last_k_gating(model)
else:
    print("[Resume] Fresh start from base model")
    base_model = build_base_whisper(model_path)
    model = get_peft_model(base_model, make_lora_config())
    apply_last_k_gating(model)

# Optional: cap generation during eval/predict (works across versions)
try:
    gc = getattr(model, "generation_config", None)
    if gc is not None:
        if hasattr(gc, "max_new_tokens"):
            gc.max_new_tokens = 225
        elif hasattr(gc, "max_length"):
            gc.max_length = 225
except Exception:
    pass

# =========================
# Metrics
# =========================
wer_metric = evaluate.load("wer")
def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    if isinstance(pred_ids, (tuple, list)):
        pred_ids = pred_ids[0]
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_ids[label_ids == -100] = tokenizer.pad_token_id
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

# =========================
# Hourly checkpoint callback
# =========================
class HourlyCheckpointCallback(TrainerCallback):
    def __init__(self, save_dir, interval_seconds=3600, keep_last=2):
        self.save_dir = save_dir
        self.interval = interval_seconds
        self.keep_last = keep_last
        self.last_save_time = None
        self.saved = []
    def on_train_begin(self, args, state, control, **kwargs):
        self.last_save_time = time.time()
        return control
    def on_step_end(self, args, state, control, **kwargs):
        now = time.time()
        if now - self.last_save_time >= self.interval:
            checkpoint_dir = f"{self.save_dir}/hourly-{int(state.global_step)}"
            model_ref = kwargs.get("model", None)
            if model_ref is None and hasattr(self, "trainer") and hasattr(self.trainer, "model"):
                model_ref = self.trainer.model
            if model_ref is not None:
                model_ref.save_pretrained(checkpoint_dir)
                tokenizer.save_pretrained(checkpoint_dir)
                processor.save_pretrained(checkpoint_dir)
                print(f"\n[HourlyCheckpoint] Saved fallback checkpoint at step {state.global_step} → {checkpoint_dir}")
            self.last_save_time = now
            self.saved.append(checkpoint_dir)
            if len(self.saved) > self.keep_last:
                old = self.saved.pop(0)
                if os.path.exists(old):
                    shutil.rmtree(old, ignore_errors=True)
                    print(f"[HourlyCheckpoint] Removed old checkpoint {old}")
        return control

# =========================
# TrainingArguments (version-proof, no inspect)
# =========================
def build_training_args():
    base = dict(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=16,
        learning_rate=LEARNING_RATE,
        warmup_steps=1000,
        num_train_epochs=NUM_EPOCHS,
        save_steps=1000,
        eval_steps=1000,
        logging_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        push_to_hub=False,
        report_to=[],
    )

    # Try modern first
    try:
        return Seq2SeqTrainingArguments(
            **base,
            predict_with_generate=True,
            evaluation_strategy="steps",
            generation_max_length=225,
            lr_scheduler_type="cosine",
        )
    except TypeError:
        pass

    # Mid versions
    try:
        return Seq2SeqTrainingArguments(
            **base,
            predict_with_generate=True,
            evaluate_during_training=True,
            generation_max_length=225,
        )
    except TypeError:
        pass

    # Very old
    try:
        return Seq2SeqTrainingArguments(
            **base,
            evaluate_during_training=True,
        )
    except TypeError:
        pass

    # Minimal fallback
    return Seq2SeqTrainingArguments(**base)

training_args = build_training_args()
hourly_callback = HourlyCheckpointCallback(save_dir=OUTPUT_DIR, interval_seconds=3600, keep_last=2)

try:
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor,
        callbacks=[hourly_callback]
    )
except TypeError:
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        callbacks=[hourly_callback]
    )

# =========================
# Safe resume wrapper
# =========================
def train_with_safe_resume(trainer, resume_ckpt: str | None):
    if not resume_ckpt:
        return trainer.train()
    try:
        return trainer.train(resume_from_checkpoint=resume_ckpt)
    except ValueError as e:
        if "parameter group" in str(e).lower():
            for fn in ("optimizer.pt", "scheduler.pt"):
                fp = os.path.join(resume_ckpt, fn)
                if os.path.exists(fp):
                    os.remove(fp)
            print("[Resume] Optimizer mismatch. Dropped optimizer/scheduler; resuming weights-only.")
            return trainer.train(resume_from_checkpoint=resume_ckpt)
        raise

print(f"Training on Common Voice v17 - Language: {LANGUAGE}")
# recompute in case new checkpoints were created
resume_ckpt = latest_hf_checkpoint(OUTPUT_DIR) if os.path.exists(OUTPUT_DIR) else None
train_with_safe_resume(trainer, resume_ckpt)

# =========================
# Final merge & clean export
# =========================
try:
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(
        OUTPUT_DIR,
        safe_serialization=False,  # -> pytorch_model.bin
        max_shard_size="20GB"
    )
    print(f"Merged model saved at {OUTPUT_DIR} (pytorch_model.bin)")
except Exception as e:
    print(f"Merge failed ({type(e).__name__}: {e}). Saving LoRA model instead.")
    trainer.model.save_pretrained(
        OUTPUT_DIR,
        safe_serialization=False,
        max_shard_size="20GB"
    )

processor.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("Done.")
