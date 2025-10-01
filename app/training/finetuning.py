#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Whisper LoRA finetuning with:
# - Dataset preprocessing cache (load_from_disk/save_to_disk) [DDP-safe]
# - Whisper-safe Trainer (no processing_class; whitelist inputs)
# - Auto-resume from latest checkpoint or merged full model
# - REF/HYP printing during eval
# - WER & CER metrics
# - FIXED: prevent stray `input_ids` from reaching Whisper.forward
# - DDP: rank-0-only dataset build + sentinel, other ranks wait & load

import os
import re
import time
import glob
import torch
import shutil
import inspect
import numpy as np
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union, Optional

from datasets import load_dataset, Audio, DatasetDict, load_from_disk
from huggingface_hub.errors import GatedRepoError

from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, PeftModel
from app.config.config import VLLM_CONFIG

MODEL_PATHS = {name: cfg.model_path for name, cfg in VLLM_CONFIG.items()}

# ---------- Config ----------
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_NAME = os.getenv("TRAINING_TARGET__MODEL_NAME", "large-v2")  # e.g. "medium", "large-v2"
model_path = MODEL_PATHS[MODEL_NAME]
OUTPUT_DIR = os.path.join(PERSISTENT_DIR, "models", f"whisper-{MODEL_NAME}-finetuned")

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")

TASK = os.getenv("TASK", "transcribe")      # "transcribe" or "translate"
LANGUAGE = os.getenv("LANGUAGE", "bn")      # e.g., "bn"
HF_DATASET = os.getenv("HF_DATASET", "mozilla-foundation/common_voice_17_0")
TARGET_SR = int(os.getenv("TARGET_SR", "16000"))

# REF/HYP sampling
SAMPLE_PREDS_N = int(os.getenv("SAMPLE_PREDS_N", "3"))
SAMPLE_EVERY_N_EVAL = int(os.getenv("SAMPLE_EVERY_N_EVAL", "2"))

# Dataset preprocessing cache path
DATASET_CACHE_DIR = os.path.join(
    PERSISTENT_DIR, "datasets", f"cv17-{LANGUAGE}-{TARGET_SR}-{MODEL_NAME}"
)
DATASET_READY_SENTINEL = os.path.join(DATASET_CACHE_DIR, "_READY")

CONF = {
    "medium":   {"lora_r": 16, "lora_alpha": 32,  "lora_dropout": 0.1, "last_k": 8, "lr": 1e-4, "epochs": 6},
    "large-v2": {"lora_r": 32, "lora_alpha": 64,  "lora_dropout": 0.1, "last_k": 8, "lr": 5e-5, "epochs": 5},
}
C = CONF[MODEL_NAME]
LORA_R = C["lora_r"]
LORA_ALPHA = C["lora_alpha"]
LORA_DROPOUT = C["lora_dropout"]
LAST_K_DECODER_LAYERS = C["last_k"]
LEARNING_RATE = C["lr"]
NUM_EPOCHS = C["epochs"]
LORA_WIDE = os.getenv("LORA_WIDE", "0") == "1"

TARGET_LORA_MODULES_NARROW = [
    "self_attn.q_proj", "self_attn.v_proj",
    "encoder_attn.q_proj", "encoder_attn.v_proj",
]

TARGET_LORA_MODULES_WIDE = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
    "encoder_attn.q_proj", "encoder_attn.k_proj", "encoder_attn.v_proj", "encoder_attn.out_proj",
    "fc1", "fc2"
]

TARGET_LORA_MODULES = TARGET_LORA_MODULES_WIDE if LORA_WIDE else TARGET_LORA_MODULES_NARROW

GRAD_CHKPT = os.getenv("GRAD_CHKPT", "1") == "1"
HOURLY_CKPT = os.getenv("HOURLY_CKPT", "1") == "1"
GEN_MAX_NEW_TOKENS = int(os.getenv("GEN_MAX_NEW_TOKENS", "80"))
EVAL_STEPS_DEFAULT = int(os.getenv("EVAL_STEPS", "500"))
SAVE_STEPS_DEFAULT = int(os.getenv("SAVE_STEPS", "500"))
PREDICT_WITH_GENERATE = os.getenv("PREDICT_WITH_GENERATE", "1") == "1"

NUM_CPU = max(1, os.cpu_count() or 1)

# ---------- DDP helpers ----------
def _ddp_is_initialized():
    return torch.distributed.is_available() and torch.distributed.is_initialized()

def _rank() -> int:
    if _ddp_is_initialized():
        try:
            return torch.distributed.get_rank()
        except Exception:
            pass
    # Fall back to HF/Trainer env (set by torchrun)
    try:
        return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "-1")))
    except Exception:
        return -1

def _is_main_process() -> bool:
    r = _rank()
    return (r == 0) or (r == -1)

def _world_size() -> int:
    if _ddp_is_initialized():
        try:
            return torch.distributed.get_world_size()
        except Exception:
            pass
    try:
        return int(os.environ.get("WORLD_SIZE", "1"))
    except Exception:
        return 1

def _barrier():
    if _ddp_is_initialized():
        torch.distributed.barrier()

# ---------- Helpers ----------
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

def _resample_linear_np(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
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

def _resample_with_pedalboard(x_fc: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    try:
        from pedalboard import Pedalboard, Resample
        board = Pedalboard([Resample(target_sr)])
        y_fc = board(x_fc.astype(np.float32, copy=False), sr)
        return y_fc.astype(np.float32, copy=False)
    except Exception:
        mono = _mix_to_mono(x_fc)
        mono_rs = _resample_linear_np(mono, sr, target_sr)
        return mono_rs[:, None]

def _mono_and_resample(arr: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    x_fc = _frames_channels(arr)
    y_fc = _resample_with_pedalboard(x_fc, sr, target_sr)
    y_mono = _mix_to_mono(y_fc)
    return y_mono

# ---------- Data: build or load cached (DDP-safe) ----------
def _wait_for_ready_sentinel(path: str, timeout_s: int = 3600):
    start = time.time()
    while not os.path.exists(path):
        time.sleep(1.0)
        if timeout_s and (time.time() - start) > timeout_s:
            raise TimeoutError(f"Timed out waiting for dataset sentinel: {path}")

def build_or_load_preprocessed_dataset():
    # If cache folder exists but sentinel not present yet, non-main ranks should wait.
    if os.path.exists(DATASET_CACHE_DIR) and not os.path.exists(DATASET_READY_SENTINEL):
        if not _is_main_process():
            print(f"[Data][DDP] Cache directory found but not ready; waiting for sentinel at {DATASET_READY_SENTINEL} ...")
            _wait_for_ready_sentinel(DATASET_READY_SENTINEL)
            print(f"[Data][DDP] Sentinel detected; loading from {DATASET_CACHE_DIR}")
            return load_from_disk(DATASET_CACHE_DIR)

    # If cache is fully ready, everyone loads.
    if os.path.exists(DATASET_READY_SENTINEL):
        print(f"[Data] Loaded preprocessed dataset from cache: {DATASET_CACHE_DIR}")
        return load_from_disk(DATASET_CACHE_DIR)

    # DDP: only main process builds & writes, others wait.
    if not _is_main_process():
        print("[Data][DDP] Waiting for rank 0 to build dataset cache...")
        _wait_for_ready_sentinel(DATASET_READY_SENTINEL)
        print(f"[Data][DDP] Cache ready; loading from {DATASET_CACHE_DIR}")
        return load_from_disk(DATASET_CACHE_DIR)

    # ---------- Rank 0: build ----------
    print(f"Loading Common Voice v17 for language: {LANGUAGE}")
    try:
        try:
            raw_ds = load_dataset(HF_DATASET, LANGUAGE, token=HUGGINGFACE_TOKEN, trust_remote_code=True)
        except TypeError:
            raw_ds = load_dataset(HF_DATASET, LANGUAGE, use_auth_token=HUGGINGFACE_TOKEN, trust_remote_code=True)
    except GatedRepoError as e:
        raise SystemExit(
            "Access to Common Voice v17 is gated. "
            "1) Accept the dataset terms on HF, and "
            "2) set HUGGINGFACE_TOKEN (a read token) in the environment."
        ) from e

    # cleanup without decoding
    raw_ds = raw_ds.cast_column("audio", Audio(decode=False))

    cols_to_keep = ["audio", "sentence"]
    for split in list(raw_ds.keys()):
        raw_ds[split] = raw_ds[split].filter(
            lambda ex: ex.get("sentence") is not None and ex["sentence"].strip() != ""
        )
        raw_ds[split] = raw_ds[split].map(lambda ex: {"sentence": clean_text(ex["sentence"])})

        present = [c for c in cols_to_keep if c in raw_ds[split].column_names]
        raw_ds[split] = raw_ds[split].remove_columns([c for c in raw_ds[split].column_names if c not in present])

    # decode audio; keep stereo
    raw_ds = raw_ds.cast_column("audio", Audio(decode=True, mono=False))

    dataset = DatasetDict({
        "train": raw_ds["train"],
        "test": raw_ds["test"],
    })
    dataset["validation"] = raw_ds["validation"] if "validation" in raw_ds else raw_ds["test"]

    # build processors
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
    tokenizer = WhisperTokenizer.from_pretrained(model_path, language=LANGUAGE, task=TASK)
    processor = WhisperProcessor.from_pretrained(model_path, language=LANGUAGE, task=TASK)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    def prepare_batch(batch):
        audio = batch["audio"]
        arr = np.asarray(audio["array"])
        sr = int(audio["sampling_rate"])
        arr16k = _mono_and_resample(arr, sr, TARGET_SR)

        batch["input_features"] = feature_extractor(arr16k, sampling_rate=TARGET_SR).input_features[0]
        # IMPORTANT: don't use __dict__; also avoid adding special tokens here
        tok = tokenizer(batch["sentence"], add_special_tokens=False)
        ids = tok["input_ids"] + [tokenizer.eos_token_id]
        batch["labels"] = ids
        return batch

    # Scale preprocessing workers per rank to avoid CPU oversubscription
    num_proc_total = os.cpu_count() or 1
    num_proc = max(1, num_proc_total // max(1, _world_size()))
    num_proc = min(8, num_proc)

    dataset = dataset.map(
        prepare_batch,
        remove_columns=dataset["train"].column_names,
        num_proc=num_proc,
    )

    os.makedirs(os.path.dirname(DATASET_CACHE_DIR), exist_ok=True)
    dataset.save_to_disk(DATASET_CACHE_DIR)
    # Write sentinel last to signal completion atomically
    with open(DATASET_READY_SENTINEL, "w", encoding="utf-8") as f:
        f.write("ready\n")
    print(f"[Data] Saved preprocessed dataset to {DATASET_CACHE_DIR} (ready)")

    # Optional barrier if DDP already initialized at this point
    _barrier()

    return dataset

dataset = build_or_load_preprocessed_dataset()

# Recreate processors (fast on subsequent runs)
feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
tokenizer = WhisperTokenizer.from_pretrained(model_path, language=LANGUAGE, task=TASK)
processor = WhisperProcessor.from_pretrained(model_path, language=LANGUAGE, task=TASK)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if processor.tokenizer.pad_token is None:
    processor.tokenizer.pad_token = processor.tokenizer.eos_token

# ---------- Collator ----------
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

# ---------- Model build / resume ----------
def is_peft_checkpoint(path: str) -> bool:
    return os.path.exists(os.path.join(path, "adapter_config.json")) or \
           os.path.exists(os.path.join(path, "adapter_model.bin")) or \
           os.path.exists(os.path.join(path, "adapter_model.safetensors"))

def is_merged_full_model(path: str) -> bool:
    cfg = os.path.join(path, "config.json")
    pt = os.path.join(path, "pytorch_model.bin")
    sf = os.path.join(path, "model.safetensors")
    return os.path.exists(cfg) and (os.path.exists(pt) or os.path.exists(sf)) and not is_peft_checkpoint(path)

def find_latest_resume_path(base_dir: str) -> Optional[str]:
    if not os.path.exists(base_dir):
        return None
    candidates = glob.glob(os.path.join(base_dir, "checkpoint-*")) + glob.glob(os.path.join(base_dir, "hourly-*"))

    def score(p):
        bn = os.path.basename(p)
        step = None
        for prefix in ("checkpoint-", "hourly-"):
            if bn.startswith(prefix):
                try:
                    step = int(bn.split("-", 1)[1])
                except Exception:
                    step = None
        return (1 if step is not None else 0, step if step is not None else 0, os.path.getmtime(p))

    if candidates:
        candidates.sort(key=score, reverse=True)
        return candidates[0]
    if is_merged_full_model(base_dir):
        return base_dir
    return None

def build_base_whisper():
    m = WhisperForConditionalGeneration.from_pretrained(model_path)
    m.config.pad_token_id = tokenizer.pad_token_id
    m.config.eos_token_id = tokenizer.eos_token_id
    try:
        m.generation_config.pad_token_id = tokenizer.pad_token_id
        m.generation_config.eos_token_id = tokenizer.eos_token_id
        m.generation_config.suppress_tokens = processor.get_suppress_tokens()
    except Exception:
        pass
    if GRAD_CHKPT:
        m.gradient_checkpointing_enable()
    # important for training speed/stability
    m.config.use_cache = False
    return m

resume_path = find_latest_resume_path(OUTPUT_DIR)
resumed_from = None

if resume_path and is_peft_checkpoint(resume_path):
    print(f"[Resume] LoRA checkpoint: {resume_path}")
    base = build_base_whisper()
    model = PeftModel.from_pretrained(base, resume_path, is_trainable=True)
    resumed_from = resume_path
elif resume_path and is_merged_full_model(resume_path):
    print(f"[Resume] Merged full model at {resume_path} (continuing full-model finetune).")
    model = WhisperForConditionalGeneration.from_pretrained(resume_path)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    try:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.suppress_tokens = processor.get_suppress_tokens()
        model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
            language=LANGUAGE, task=TASK
        )
    except Exception:
        pass
    model.config.use_cache = False
    resumed_from = resume_path
else:
    model = build_base_whisper()
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_LORA_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    if GRAD_CHKPT:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            # Older Transformers/PyTorch don’t support this kwarg.
            # In that case, either upgrade (recommended) or keep GRAD_CHKPT=0.
            model.gradient_checkpointing_enable()
            print("[warn] Non-reentrant checkpointing not supported by your stack.")

# ---------- Metrics ----------
wer_metric = evaluate.load("wer")
try:
    cer_metric = evaluate.load("cer")
except Exception:
    cer_metric = None

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    if isinstance(pred_ids, (tuple, list)):
        pred_ids = pred_ids[0]
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_ids[label_ids == -100] = tokenizer.pad_token_id
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    out = {"wer": wer_metric.compute(predictions=pred_str, references=label_str)}
    if cer_metric is not None:
        try:
            out["cer"] = cer_metric.compute(predictions=pred_str, references=label_str)
        except Exception:
            pass
    return out

# ---------- Callbacks ----------
class HourlyCheckpointCallback(TrainerCallback):
    def __init__(self, save_dir, interval_seconds=3600, keep_last=2, enabled=False):
        self.save_dir = save_dir
        self.interval = interval_seconds
        self.keep_last = keep_last
        self.enabled = enabled
        self.last_save_time = None
        self.saved = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.last_save_time = time.time()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if not self.enabled:
            return control

        # Rank 0 only
        is_main_process = (getattr(args, "local_rank", -1) in (0, -1))
        now = time.time()
        if is_main_process and now - self.last_save_time >= self.interval:
            checkpoint_dir = f"{self.save_dir}/hourly-{int(state.global_step)}"
            model_ref = kwargs.get("model", None)
            if model_ref is None and hasattr(self, "trainer") and hasattr(self.trainer, "model"):
                model_ref = self.trainer.model
            if model_ref is not None:
                model_ref.save_pretrained(checkpoint_dir)
                tokenizer.save_pretrained(checkpoint_dir)
                processor.save_pretrained(checkpoint_dir)
                print(f"\n[HourlyCheckpoint] Saved at step {state.global_step} → {checkpoint_dir}")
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

class SamplePredsCallback(TrainerCallback):
    def __init__(self, processor: WhisperProcessor, tokenizer: WhisperTokenizer, eval_dataset, sample_size=3, log_path=None, every_n_eval=2):
        self.processor = processor
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.sample_size = min(sample_size, len(eval_dataset) if eval_dataset is not None else 0)
        self.log_path = log_path
        self.every_n_eval = max(1, int(every_n_eval))
        self._indices = list(range(self.sample_size))

    def on_evaluate(self, args, state, control, **kwargs):
        if self.sample_size <= 0 or self.eval_dataset is None:
            return control
        if args.eval_steps and args.eval_steps > 0:
            if (int(state.global_step) // int(args.eval_steps)) % self.every_n_eval != 0:
                return control
        model = kwargs.get("model") or (hasattr(self, "trainer") and getattr(self.trainer, "model", None))
        if model is None:
            return control
        base_model = getattr(model, "module", model)
        base_model.eval()
        exs = [self.eval_dataset[i] for i in self._indices]
        inp = [{"input_features": ex["input_features"]} for ex in exs]
        batch = self.processor.feature_extractor.pad(inp, return_tensors="pt")
        refs = []
        for ex in exs:
            lab = ex.get("labels")
            if isinstance(lab, (list, np.ndarray)):
                refs.append(self.tokenizer.decode(lab, skip_special_tokens=True))
            else:
                refs.append("")
        device = next(base_model.parameters()).device
        with torch.no_grad():
            feats = batch["input_features"].to(device)
            forced_decoder_ids = processor.get_decoder_prompt_ids(
                language=tokenizer.language, task=TASK
            )
            gen_ids = base_model.generate(
                input_features=feats,
                max_new_tokens=GEN_MAX_NEW_TOKENS,
                repetition_penalty=1.05,
                length_penalty=0.8,
                no_repeat_ngram_size=3,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                suppress_tokens=processor.get_suppress_tokens(),
                forced_decoder_ids=forced_decoder_ids,
            )

        hyps = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        header = f"\n[EvalSamples @ step {int(state.global_step)}]"
        print(header)
        lines = [header]
        for i, (r, h) in enumerate(zip(refs, hyps), 1):
            msg = f"#{i}\nREF: {r}\nHYP: {h}"
            print(msg)
            lines.append(msg)
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            except Exception:
                pass
        return control

hourly_callback = HourlyCheckpointCallback(save_dir=OUTPUT_DIR, interval_seconds=3600, keep_last=2, enabled=HOURLY_CKPT)
samples_callback = SamplePredsCallback(
    processor=processor,
    tokenizer=tokenizer,
    eval_dataset=dataset["validation"],
    sample_size=SAMPLE_PREDS_N,
    log_path=os.path.join(OUTPUT_DIR, "samples.log"),
    every_n_eval=SAMPLE_EVERY_N_EVAL,
)

# ---------- TrainingArguments ----------
def _bf16_supported() -> bool:
    try:
        return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    except Exception:
        return False

def build_training_args():
    SAVE_STEPS = SAVE_STEPS_DEFAULT
    EVAL_STEPS = EVAL_STEPS_DEFAULT
    base_common = dict(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=int(os.getenv("BATCH", "4")),
        gradient_accumulation_steps=int(os.getenv("GRAD_ACC", "2")),
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        logging_steps=50,
        save_steps=SAVE_STEPS,
        eval_steps=EVAL_STEPS,
        weight_decay=0.01,
        max_grad_norm=1.0,
        dataloader_num_workers=int(os.getenv("DL_WORKERS", str(min(8, NUM_CPU)))),
    )

    params = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters)
    kw = {}

    def maybe(k, v):
        if k in params:
            kw[k] = v

    bf16 = _bf16_supported()
    maybe('bf16', bf16)
    if not bf16:
        maybe('fp16', torch.cuda.is_available())

    maybe('dataloader_pin_memory', True)
    maybe('dataloader_persistent_workers', True)
    maybe('dataloader_prefetch_factor', int(os.getenv("DL_PREFETCH", "2")))

    maybe('lr_scheduler_type', 'cosine')
    maybe('warmup_ratio', 0.1)
    maybe('label_smoothing_factor', 0.05)
    maybe('predict_with_generate', PREDICT_WITH_GENERATE)
    maybe('generation_max_length', GEN_MAX_NEW_TOKENS)
    maybe('logging_first_step', True)
    maybe('report_to', [])
    maybe('push_to_hub', False)
    maybe('save_total_limit', 3)

    maybe('gradient_checkpointing', GRAD_CHKPT)
    maybe('ddp_find_unused_parameters', False)
    maybe('ddp_static_graph', True)
    maybe('gradient_checkpointing_kwargs', {"use_reentrant": False})
    maybe('no_repeat_ngram_size', 3)

    if 'evaluation_strategy' in params and 'save_strategy' in params:
        kw['evaluation_strategy'] = 'steps'
        kw['save_strategy'] = 'steps'
        maybe('load_best_model_at_end', True)
        maybe('metric_for_best_model', 'wer')
        maybe('greater_is_better', False)
    else:
        maybe('load_best_model_at_end', False)

    return Seq2SeqTrainingArguments(**base_common, **kw)

training_args = build_training_args()

# ---------- Whisper-safe Trainer ----------
class WhisperTrainer(Seq2SeqTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step_for_l2 = 0

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        input_features = inputs.get("input_features")
        outputs = model(input_features=input_features, labels=labels)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

# ---------- Build Trainer (NO processing_class / tokenizer) ----------
trainer_init_params = set(inspect.signature(WhisperTrainer.__init__).parameters)
trainer_kwargs = dict(
    args=training_args,
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[cb for cb in [hourly_callback, (samples_callback if SAMPLE_PREDS_N > 0 else None)] if cb is not None],
)
if 'processing_class' in trainer_init_params:
    trainer_kwargs['processing_class'] = processor
elif 'tokenizer' in trainer_init_params:
    trainer_kwargs['tokenizer'] = tokenizer

trainer = WhisperTrainer(**trainer_kwargs)

# Keep Trainer honest about what’s allowed to flow to the model
try:
    trainer._signature_columns = ["input_features", "labels", "decoder_input_ids", "decoder_attention_mask"]
except Exception:
    pass

# Optional: explicit label_names (not required for our override, but harmless)
try:
    trainer.label_names = ["labels"]
except Exception:
    pass

# =========================
# Train (resume if possible)
# =========================
def latest_checkpoint(dir_):
    """
    Return the newest checkpoint that has a full HF trainer state (trainer_state.json).
    If none found, return None (we'll still start from weights already loaded above).
    """
    paths = glob.glob(os.path.join(dir_, "checkpoint-*")) + glob.glob(os.path.join(dir_, "hourly-*"))
    if not paths:
        return None

    def step_num(p):
        try:
            base = os.path.basename(p)
            return int(base.split("-")[-1])
        except Exception:
            return -1

    # sort newest last
    paths.sort(key=step_num)
    # walk from newest to oldest, pick the first with trainer_state.json
    for p in reversed(paths):
        if os.path.exists(os.path.join(p, "trainer_state.json")):
            return p
    return None

resume_ckpt = latest_checkpoint(OUTPUT_DIR) if os.path.exists(OUTPUT_DIR) else None

if resume_ckpt:
    print(f"[Train] Resuming from {resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)
else:
    print("[Train] Starting fresh")
    trainer.train()

# ---------- Save / Merge ----------
# Save only on rank 0 (or single-process)
is_rank0_for_save = (getattr(training_args, "local_rank", -1) in (0, -1))
if is_rank0_for_save:
    try:
        if isinstance(trainer.model, PeftModel):
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(OUTPUT_DIR)
            print(f"Merged model saved at {OUTPUT_DIR}")
        else:
            trainer.model.save_pretrained(OUTPUT_DIR)
            print(f"Full model saved at {OUTPUT_DIR}")

        tokenizer.save_pretrained(OUTPUT_DIR)
        processor.save_pretrained(OUTPUT_DIR)

    except Exception as e:
        print(f"Merge failed ({type(e).__name__}: {e}). Saving current model instead.")
        trainer.model.save_pretrained(OUTPUT_DIR)
