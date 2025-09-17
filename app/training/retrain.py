import os
import re
import glob
import json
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

# from app.utils.model.merge import merge_models
from app.config.config import VLLM_CONFIG
MODEL_PATHS = {name: cfg.model_path for name, cfg in VLLM_CONFIG.items()}

# ---------------- Config ----------------
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")

MODEL_NAME = "medium"
model_path = MODEL_PATHS[MODEL_NAME]
OUTPUT_DIR = os.path.join(PERSISTENT_DIR, "models", f"whisper-{MODEL_NAME}-finetuned")

TASK = "transcribe"                     # "transcribe" or "translate"
LANGUAGE = os.getenv("LANGUAGE", "bn")  # Common Voice v17 subset code
HF_DATASET = "mozilla-foundation/common_voice_17_0"
TARGET_SR = 16000

print(f"Training {MODEL_NAME} started:")
print("="*30)

# ---------------- Helpers ----------------
def clean_text(text):
    text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"<.*?>", "", text)
    return " ".join(text.split())

def _frames_channels(x: np.ndarray) -> np.ndarray:
    """
    Return audio shaped as (frames, channels), float32.
    Accepts:
      - (frames,)
      - (frames, channels)
      - (channels, frames)
    """
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    elif x.ndim == 2:
        h, w = x.shape
        if h <= 8 and w > 8:  # likely (channels, frames)
            x = x.T
    else:
        x = x.reshape(-1, 1)
    return x.astype(np.float32, copy=False)

def _mix_to_mono(x_fc: np.ndarray) -> np.ndarray:
    # x_fc: (frames, channels) -> (frames,)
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
    """
    Try pedalboard.Resample; fall back to NumPy if unavailable.
    """
    try:
        from pedalboard import Pedalboard, Resample  # MixToMono may not exist in your build
        board = Pedalboard([Resample(target_sr)])
        y_fc = board(x_fc.astype(np.float32, copy=False), sr)  # (frames, channels)
        return y_fc.astype(np.float32, copy=False)
    except Exception:
        # Fall back: mono first, then NumPy resample
        mono = _mix_to_mono(x_fc)
        mono_rs = _resample_linear_np(mono, sr, target_sr)
        return mono_rs[:, None]

def _mono_and_resample(arr: np.ndarray, sr: int) -> np.ndarray:
    """
    Resample to 16k (prefer pedalboard.Resample), then mix to mono in NumPy.
    Returns mono 1D float32.
    """
    x_fc = _frames_channels(arr)
    y_fc = _resample_with_pedalboard(x_fc, sr, TARGET_SR)
    y_mono = _mix_to_mono(y_fc)
    return y_mono

# ---------------- Load Common Voice v17 ----------------
# Avoid any Datasets-driven mono/resample (those call librosa/numba).
print(f"Loading Common Voice v17 for language: {LANGUAGE}")
raw_ds = load_dataset(HF_DATASET, LANGUAGE)

# Avoid decoding audio during text filtering/cleaning to prevent librosa imports
raw_ds = raw_ds.cast_column("audio", Audio(decode=False))

# Keep only needed columns and ensure sentence exists, with basic cleanup
cols_to_keep = ["audio", "sentence"]
for split in list(raw_ds.keys()):
    raw_ds[split] = raw_ds[split].filter(
        lambda ex: ex.get("sentence") is not None and ex["sentence"].strip() != ""
    )
    raw_ds[split] = raw_ds[split].map(lambda ex: {"sentence": clean_text(ex["sentence"])})
    present = [c for c in cols_to_keep if c in raw_ds[split].column_names]
    raw_ds[split] = raw_ds[split].remove_columns([c for c in raw_ds[split].column_names if c not in present])

# Re-enable decoding, but DO NOT mono or resample here (avoids librosa).
raw_ds = raw_ds.cast_column("audio", Audio(decode=True, mono=False))

# Create a DatasetDict with train/validation/test
dataset = DatasetDict({
    "train": raw_ds["train"],
    "test": raw_ds["test"],
})
dataset["validation"] = raw_ds["validation"] if "validation" in raw_ds else raw_ds["test"]

# ---------------- Processor / Tokenizer (prefer OUTPUT_DIR if present) ----------------
def path_exists(p):
    return os.path.exists(p)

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

# Ensure a padding token exists (use EOS), and align processor
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if processor.tokenizer.pad_token is None:
    processor.tokenizer.pad_token = processor.tokenizer.eos_token

# ---------------- Preprocessing ----------------
def prepare_batch(batch):
    audio = batch["audio"]  # {'array': np.ndarray, 'sampling_rate': int, 'path': str}
    arr = np.asarray(audio["array"])
    sr = int(audio["sampling_rate"])

    # Resample to 16k with pedalboard.Resample if available; mono in NumPy
    arr16k = _mono_and_resample(arr, sr)

    # Extract features at 16k (no internal resampling needed)
    batch["input_features"] = feature_extractor(arr16k, sampling_rate=TARGET_SR).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch

num_proc = os.cpu_count() or 1
dataset = dataset.map(
    prepare_batch,
    remove_columns=dataset["train"].column_names,
    num_proc=min(8, num_proc)
)

# ---------------- Data Collator ----------------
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

# ---------------- Smart Resume Utilities ----------------
def has_hf_checkpoints(dir_):
    return len(glob.glob(os.path.join(dir_, "checkpoint-*"))) > 0

def latest_hf_checkpoint(dir_):
    ckpts = glob.glob(os.path.join(dir_, "checkpoint-*"))
    if not ckpts:
        return None
    def step_num(p):
        try:
            return int(os.path.basename(p).split("-")[-1])
        except Exception:
            return -1
    ckpts.sort(key=step_num)
    return ckpts[-1]

def has_lora_adapters(dir_):
    return (
        path_exists(os.path.join(dir_, "adapter_config.json")) or
        path_exists(os.path.join(dir_, "adapter_model.bin")) or
        path_exists(os.path.join(dir_, "adapter_model.safetensors"))
    )

def has_full_model(dir_):
    return (
        path_exists(os.path.join(dir_, "config.json")) and
        (
            path_exists(os.path.join(dir_, "pytorch_model.bin")) or
            path_exists(os.path.join(dir_, "model.safetensors"))
        )
    )

def build_base_whisper(from_path):
    m = WhisperForConditionalGeneration.from_pretrained(from_path)
    m.config.forced_decoder_ids = None
    m.config.suppress_tokens = []
    m.config.pad_token_id = tokenizer.pad_token_id
    try:
        m.generation_config.pad_token_id = tokenizer.pad_token_id
    except Exception:
        pass
    return m

resume_ckpt = latest_hf_checkpoint(OUTPUT_DIR) if path_exists(OUTPUT_DIR) else None
adapters_present = has_lora_adapters(OUTPUT_DIR) if path_exists(OUTPUT_DIR) else False
full_model_present = has_full_model(OUTPUT_DIR) if path_exists(OUTPUT_DIR) else False

# ---------------- Model + LoRA (smart resume) ----------------
if resume_ckpt:
    # Case 1: exact checkpoint resume
    print(f"[Resume] Found checkpoint → {resume_ckpt}")
    base_model = build_base_whisper(model_path)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )
    model = get_peft_model(base_model, lora_config)

elif adapters_present:
    # Case 2: LoRA adapters only
    print(f"[Resume] Found LoRA adapters in {OUTPUT_DIR}")
    base_model = build_base_whisper(model_path)
    model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)  # loads adapter weights

elif full_model_present:
    # Case 3: merged full model only
    print(f"[Resume] Found merged full model in {OUTPUT_DIR}")
    base_model = build_base_whisper(OUTPUT_DIR)  # start from merged weights
    # Reapply fresh LoRA so you can keep fine-tuning
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )
    model = get_peft_model(base_model, lora_config)

else:
    # Fresh start
    print("[Resume] No existing model artifacts; starting from base model")
    base_model = build_base_whisper(model_path)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )
    model = get_peft_model(base_model, lora_config)

# ---------------- Metrics ----------------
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

# ---------------- Hourly Checkpoint Callback ----------------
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
                print(f"\n[HourlyCheckpoint] Saved fallback checkpoint at step {state.global_step} -> {checkpoint_dir}")
            else:
                print(f"\n[HourlyCheckpoint] (skip) model ref unavailable at step {state.global_step}")
            self.last_save_time = now

            self.saved.append(checkpoint_dir)
            if len(self.saved) > self.keep_last:
                old = self.saved.pop(0)
                if os.path.exists(old):
                    shutil.rmtree(old, ignore_errors=True)
                    print(f"[HourlyCheckpoint] Removed old checkpoint {old}")
        return control

# ---------------- TrainingArguments (version-flexible) ----------------
def build_training_args():
    """
    Try modern args first; if the installed transformers version
    rejects them, progressively fall back to older-compatible flags.
    """
    base = dict(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        warmup_steps=200,
        num_train_epochs=1,
        save_steps=1000,
        eval_steps=1000,
        logging_steps=100,
        save_total_limit=2,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        push_to_hub=False,
        report_to=[],  # disable W&B etc.
    )

    # Attempt 1: modern style
    kwargs = dict(base, evaluation_strategy="steps", generation_max_length=225)
    try:
        return Seq2SeqTrainingArguments(**kwargs)
    except TypeError:
        pass

    # Attempt 2: remove evaluation_strategy, use evaluate_during_training=True (older)
    kwargs = dict(base, generation_max_length=225, evaluate_during_training=True)
    try:
        return Seq2SeqTrainingArguments(**kwargs)
    except TypeError:
        pass

    # Attempt 3: drop generation_max_length (very old)
    kwargs = dict(base, evaluate_during_training=True)
    try:
        return Seq2SeqTrainingArguments(**kwargs)
    except TypeError:
        pass

    # Attempt 4: drop predict_with_generate too (ancient)
    kwargs = dict(base)
    kwargs.pop("predict_with_generate", None)
    try:
        return Seq2SeqTrainingArguments(**kwargs)
    except TypeError as e:
        raise RuntimeError(
            f"Incompatible transformers version for provided TrainingArguments: {e}"
        )

training_args = build_training_args()

hourly_callback = HourlyCheckpointCallback(save_dir=OUTPUT_DIR, interval_seconds=3600, keep_last=2)

# Prefer processing_class if available; otherwise fall back to tokenizer=
try:
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor,  # preferred in newer versions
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
        tokenizer=tokenizer,  # fallback for older versions
        callbacks=[hourly_callback]
    )

print(f"Training on Common Voice v17 - Language: {LANGUAGE}")
if resume_ckpt:
    trainer.train(resume_from_checkpoint=resume_ckpt)
else:
    trainer.train()

# ---------------- Merge & Save (single artifact) ----------------
# Merge LoRA into the base so you can serve one model without adapters.
# --- Final merge & clean export ---
try:
    merged = trainer.model.merge_and_unload()  # folds LoRA into base weights
    merged.save_pretrained(
        OUTPUT_DIR,
        safe_serialization=False,   # -> write pytorch_model.bin
        max_shard_size="20GB"       # avoid sharding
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