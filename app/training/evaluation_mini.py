#!/usr/bin/env python3
# evaluate_whisper_batched.py

import os
import re
import io
import time
import argparse
import numpy as np
import torch
from typing import List, Dict, Union, Any

from datasets import load_dataset, Audio
import evaluate

from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
)

# Optional: only needed if evaluating with a LoRA adapter directory
try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except Exception:
    PEFT_AVAILABLE = False

# ---------------- Helpers ----------------
TARGET_SR = 16000

def clean_text(text: str) -> str:
    text = re.sub(r"<\|.*?\|>", "", text)   # strip special tags like <|en|>
    text = re.sub(r"<.*?>", "", text)       # strip any other bracketed tags
    return " ".join(text.split())

def _frames_channels(x: np.ndarray) -> np.ndarray:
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

# Singleton feature extractor (loaded once per process)
_FEATURE_EXTRACTOR = None
def _get_extractor(proc_src: str) -> WhisperFeatureExtractor:
    global _FEATURE_EXTRACTOR
    if _FEATURE_EXTRACTOR is None:
        _FEATURE_EXTRACTOR = WhisperFeatureExtractor.from_pretrained(proc_src)
    return _FEATURE_EXTRACTOR

# --- replace your _prepare_batch with this ---
def _prepare_batch(batch, proc_src: str):
    """
    Batched preprocessing: resample -> feature extract.
    `batch["audio"]` is a LIST of dicts when batched=True.
    """
    fe = _get_extractor(proc_src)

    audio_items = batch["audio"]                      # list of {"array", "sampling_rate"}
    sents = batch["sentence"]                         # list of strings

    feats_out = []
    refs_out = []

    for item, sent in zip(audio_items, sents):
        arr = np.asarray(item["array"])
        sr = int(item["sampling_rate"])
        arr16k = _mono_and_resample(arr, sr)
        feats = fe(arr16k, sampling_rate=TARGET_SR).input_features[0]
        feats_out.append(feats)
        refs_out.append(sent)

    return {"input_features": feats_out, "reference": refs_out}


def is_adapter_dir(path: str) -> bool:
    return os.path.exists(os.path.join(path, "adapter_config.json"))

def is_merged_dir(path: str) -> bool:
    if not os.path.exists(os.path.join(path, "config.json")):
        return False
    cand = [
        "model.safetensors",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "model.safetensors.index.json",
    ]
    return any(os.path.exists(os.path.join(path, c)) for c in cand)

def batch_indices(n: int, bs: int):
    for i in range(0, n, bs):
        yield i, min(i + bs, n)

# ---------------- Main evaluation ----------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Whisper (WER/CER) for a specific language.")
    parser.add_argument("--eval_dir", required=True,
                        help="Path to the fine-tuned directory. Can be a merged model dir or a LoRA adapter dir.")
    parser.add_argument("--base_model", default=None,
                        help="Base model ID or path (e.g., openai/whisper-medium). Required if --eval_dir is an adapter.")
    parser.add_argument("--language", default=os.getenv("LANGUAGE", "bn"),
                        help="Language code you fine-tuned for (e.g., 'bn').")
    parser.add_argument("--task", default=os.getenv("TASK", "transcribe"),
                        choices=["transcribe", "translate"], help="Decoding task.")
    parser.add_argument("--dataset", default="mozilla-foundation/common_voice_17_0",
                        help="HF dataset ID.")
    parser.add_argument("--subset", default=None,
                        help="Optional dataset subset (Common Voice uses language code as subset; if None, uses --language).")
    parser.add_argument("--split", default="test", help="Dataset split to evaluate on.")
    parser.add_argument("--preproc_batch_size", type=int, default=32, help="Batch size for preprocessing map().")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for generation.")
    parser.add_argument("--max_new_tokens", type=int, default=225)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--fp16", action="store_true", help="Use float16 when CUDA is available.")
    parser.add_argument("--no_cer", action="store_true", help="Skip CER computation.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of examples (after filtering).")
    parser.add_argument("--samples_to_print", type=int, default=5, help="How many sample preds to print.")
    args = parser.parse_args()

    subset = args.subset or args.language

    # ---- Device/dtype ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if (args.fp16 and device == "cuda") else torch.float32
    if device == "cuda":
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    # ---- Load processor/tokenizer/model ----
    # Prefer loading processor/tokenizer from eval_dir if present
    proc_src = args.eval_dir if os.path.exists(os.path.join(args.eval_dir, "tokenizer.json")) else (args.base_model or args.eval_dir)
    processor = WhisperProcessor.from_pretrained(proc_src, language=args.language, task=args.task)
    tokenizer = processor.tokenizer
    feature_extractor = processor.feature_extractor  # touched to ensure cache is ready

    if is_merged_dir(args.eval_dir):
        model = WhisperForConditionalGeneration.from_pretrained(args.eval_dir, dtype=dtype).to(device)
    elif is_adapter_dir(args.eval_dir):
        if not PEFT_AVAILABLE:
            raise RuntimeError("peft not installed, but --eval_dir is an adapter dir. Install `peft` or evaluate a merged model.")
        if not args.base_model:
            raise ValueError("--base_model is required when evaluating a LoRA adapter directory.")
        base = WhisperForConditionalGeneration.from_pretrained(args.base_model, dtype=dtype).to(device)
        model = PeftModel.from_pretrained(base, args.eval_dir)
    else:
        # Allow evaluating a plain base model dir/id too
        model = WhisperForConditionalGeneration.from_pretrained(args.eval_dir, dtype=dtype).to(device)

    # Match training behavior
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    # Align pad token ids
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    try:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    except Exception:
        pass
    model.eval()

    # ---- Dataset ----
    print(f"Loading dataset: {args.dataset} [{subset}] split={args.split}")
    ds = load_dataset(args.dataset, subset)

    if args.split not in ds:
        raise ValueError(f"Split '{args.split}' not found in dataset. Available: {list(ds.keys())}")

    d = ds[args.split]

    # Optional cap
    if args.limit is not None:
        d = d.select(range(min(args.limit, len(d))))

    # Keep only 'audio' + 'sentence' if present
    cols_to_keep = [c for c in ["audio", "sentence"] if c in d.column_names]
    d = d.remove_columns([c for c in d.column_names if c not in cols_to_keep])

    # Avoid auto-mono/resample by HF; get raw first
    d = d.cast_column("audio", Audio(decode=False))
    d = d.filter(lambda ex: ex.get("sentence") is not None and ex["sentence"].strip() != "")
    d = d.map(lambda ex: {"sentence": clean_text(ex["sentence"])})
    # Now decode (still not mono) so we can do our own mixing/resample
    d = d.cast_column("audio", Audio(decode=True, mono=False))

    # ---- Batched preprocessing (SINGLE PROCESS) ----
    # Memory-friendly: return only features + reference; cache to disk, not RAM.
    d = d.map(
        _prepare_batch,
        fn_kwargs={"proc_src": proc_src},
        batched=True,
        batch_size=args.preproc_batch_size,
        remove_columns=d.column_names,
        num_proc=1,                 # critical to avoid pickling issues/hangs
        keep_in_memory=False
    )

    # After map, dataset has only ['input_features', 'reference']
    n_items = len(d)
    if n_items == 0:
        raise RuntimeError("No examples after preprocessing/filtering.")

    # ---- Generation + Metrics (streaming, no full lists) ----
    forced_ids = processor.get_decoder_prompt_ids(language=args.language, task=args.task)
    wer_metric = evaluate.load("wer")
    cer_metric = None if args.no_cer else evaluate.load("cer")

    printed = 0
    start = time.time()

    print("\n===== Running generation =====")
    with torch.inference_mode():
        for lo, hi in batch_indices(n_items, args.batch_size):
            batch = d[lo:hi]  # dict of lists
            feats_list = batch["input_features"]
            refs_batch = batch["reference"]

            # stack to tensor
            batch_tensor = torch.tensor(np.stack(feats_list, axis=0), dtype=dtype, device=device)

            out_ids = model.generate(
                batch_tensor,
                forced_decoder_ids=forced_ids,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                do_sample=False,
            )
            preds_batch = processor.batch_decode(out_ids, skip_special_tokens=True)
            preds_batch = [clean_text(t) for t in preds_batch]

            # stream to metrics (no big lists in memory)
            wer_metric.add_batch(predictions=preds_batch, references=refs_batch)
            if cer_metric is not None:
                cer_metric.add_batch(predictions=preds_batch, references=refs_batch)

            # (Optional) print a few samples
            while printed < args.samples_to_print and (printed < len(preds_batch)):
                i = printed
                print("\n----- Sample prediction -----")
                print(f"[ref] {refs_batch[i]}")
                print(f"[hyp] {preds_batch[i]}")
                printed += 1

    elapsed = time.time() - start
    ips = n_items / elapsed if elapsed > 0 else 0.0

    # ---- Final Metrics ----
    wer = wer_metric.compute()
    report = {
        "language": args.language,
        "task": args.task,
        "num_examples": n_items,
        "preproc_batch_size": args.preproc_batch_size,
        "batch_size": args.batch_size,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_sec": round(elapsed, 3),
        "items_per_sec": round(ips, 3),
        "WER": wer,
    }
    if cer_metric is not None:
        report["CER"] = cer_metric.compute()

    print("\n===== Evaluation Results =====")
    for k, v in report.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()

    """
        python -m app.training.evaluation_mini \
            --eval_dir tmp/models/whisper-medium-finetuned-merged \
            --language bn \
            --task transcribe \
            --batch_size 8 --num_beams 1 --fp16

            
        python -m app.training.evaluation_mini \
            --eval_dir tmp/models/whisper-medium-finetuned \
            --base_model openai/whisper-medium \
            --language bn \
            --task transcribe \
            --batch_size 8 --num_beams 1 --fp16

        python -m app.training.evaluation_mini --eval_dir ... --language bn --split validation --limit 500
    """