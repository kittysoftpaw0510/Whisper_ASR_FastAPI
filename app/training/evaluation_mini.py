# app/training/evaluation_mini.py

import re
import time
import argparse
from typing import Any, List, Tuple

import numpy as np
import torch
from datasets import load_dataset, Audio
import evaluate
from transformers import WhisperProcessor, WhisperForConditionalGeneration

TARGET_SR = 16000

# ---------- text + audio helpers ----------
def clean_text(text: str) -> str:
    text = re.sub(r"<\|.*?\|>", "", text or "")
    text = re.sub(r"<.*?>", "", text)
    return " ".join(text.split())

def to_mono_16k(arr: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 2:
        if x.shape[1] > 1:
            x = x.mean(axis=1)
        else:
            x = x[:, 0]
    if sr == TARGET_SR:
        return x, sr
    n = x.shape[0]
    new_n = int(round(n * (TARGET_SR / float(sr))))
    if new_n <= 1 or n <= 1:
        return np.zeros(max(new_n, 1), dtype=np.float32), TARGET_SR
    xp = np.arange(n, dtype=np.float64)
    x_new = np.linspace(0, n - 1, num=new_n, dtype=np.float64)
    y = np.interp(x_new, xp, x).astype(np.float32, copy=False)
    return y, TARGET_SR

def batch_indices(n: int, bs: int):
    for i in range(0, n, bs):
        yield i, min(i + bs, n)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Evaluate Whisper locally; print REF/HYP pairs.")
    ap.add_argument("--model_dir", required=True, help="Local finetuned/merged dir or HF ID (weights).")
    ap.add_argument("--processor_src", default=None,
                    help="Tokenizer/processor path or HF ID (recommended: base model id, e.g. openai/whisper-large-v2). "
                         "Defaults to --model_dir if not set.")
    ap.add_argument("--dataset", default="mozilla-foundation/common_voice_17_0")
    ap.add_argument("--subset", default="bn", help="HF subset (Common Voice uses language code).")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None, help="Cap #examples.")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_beams", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=225)
    ap.add_argument("--fp16", action="store_true", help="Run model in fp16 if CUDA is available.")
    ap.add_argument("--force_fp32_model", action="store_true",
                    help="Force-load model in float32 (overrides --fp16). Useful to rule out fp16 issues.")
    ap.add_argument("--language", default="bn")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    ap.add_argument("--prompt_bias", action="store_true", help="Use a small Bangla prompt hint.")
    ap.add_argument("--prompt_text", default="এই অডিওটি বাংলা ভাষায়।")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.force_fp32_model:
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.float16 if (args.fp16 and device == "cuda") else torch.float32

    proc_src = args.processor_src or args.model_dir  # <-- key: let tokenizer come from base, if you pass it
    processor = WhisperProcessor.from_pretrained(proc_src, language=args.language, task=args.task)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model
    model = WhisperForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=torch_dtype).to(device)
    model.eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    try:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    except Exception:
        pass

    # Keep standard suppress list
    try:
        model.generation_config.suppress_tokens = processor.get_suppress_tokens()
    except Exception:
        pass

    # Optional: forced decoder prompt (harmless alongside language/task)
    try:
        model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
            language=args.language, task=args.task
        )
    except Exception:
        pass

    # Dataset
    print(f"Loading dataset: {args.dataset} [{args.subset}] split={args.split}")
    ds_all = load_dataset(args.dataset, args.subset)
    if args.split not in ds_all:
        raise ValueError(f"Split '{args.split}' not found. Available: {list(ds_all.keys())}")
    d = ds_all[args.split]
    if args.limit is not None:
        d = d.select(range(min(args.limit, len(d))))

    # Only keep what we need; decode without auto-mono (we’ll do our own mix+resample)
    cols_to_keep = [c for c in ["audio", "sentence"] if c in d.column_names]
    d = d.remove_columns([c for c in d.column_names if c not in cols_to_keep])
    d = d.cast_column("audio", Audio(decode=True, mono=False))
    d = d.filter(lambda ex: ex.get("sentence") is not None and ex["sentence"].strip() != "")

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    total = len(d)
    start = time.time()
    printed = 0

    fe = processor.feature_extractor
    pad_val = fe.padding_value

    # Optional prompt bias
    prompt_ids = None
    if args.prompt_bias and args.prompt_text.strip():
        try:
            prompt_ids = processor.get_prompt_ids(args.prompt_text.strip())
        except Exception:
            prompt_ids = None

    print("\n===== Running generation =====")
    with torch.inference_mode():
        for lo, hi in batch_indices(total, args.batch_size):
            batch = d[lo:hi]
            audios = batch["audio"]
            refs: List[str] = [clean_text(t) for t in batch["sentence"]]

            # Prepare features (float32) for the batch
            feats_list: List[np.ndarray] = []
            for item in audios:
                arr = np.asarray(item["array"])
                sr = int(item["sampling_rate"])
                mono16k, _ = to_mono_16k(arr, sr)
                fe_out = fe(mono16k, sampling_rate=TARGET_SR)
                feats_list.append(fe_out.input_features[0])  # (T, M)

            # --- dtype-safe path ---
            # 1) Build inputs in FP32 for reliable mask computation
            inputs_fp32 = torch.tensor(np.stack(feats_list, axis=0), dtype=torch.float32, device=device)

            # 2) Build attention mask from padding frames in FP32
            valid_frame = (inputs_fp32 != pad_val).any(dim=-1)  # (B, T)
            attn = valid_frame.to(torch.long)

            # 3) Cast inputs to model dtype (e.g., fp16) to match conv1d/bias
            inputs = inputs_fp32.to(model.dtype)

            gen_kwargs = dict(
                attention_mask=attn,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                do_sample=False,
                language=args.language,   # hard-force Bangla
                task=args.task,
            )
            if prompt_ids is not None:
                gen_kwargs["prompt_ids"] = prompt_ids

            out_ids = model.generate(inputs, **gen_kwargs)
            hyps: List[str] = [clean_text(t) for t in processor.batch_decode(out_ids, skip_special_tokens=True)]

            wer_metric.add_batch(predictions=hyps, references=refs)
            cer_metric.add_batch(predictions=hyps, references=refs)

            # Print all REF/HYP pairs in this batch
            for r, h in zip(refs, hyps):
                print("\n----- Sample prediction -----")
                print(f"[ref] {r}")
                print(f"[hyp] {h}")
                printed += 1

    elapsed = time.time() - start
    wer = wer_metric.compute()
    cer = cer_metric.compute()

    print("\n===== Evaluation Results =====")
    print(f"Count: {printed}")
    print(f"WER:   {wer:.6f}")
    print(f"CER:   {cer:.6f}")
    print(f"Time:  {elapsed:.2f}s")

if __name__ == "__main__":
    main()


"""
Examples:

# Evaluate finetuned model
python -m app.training.evaluation_mini \
  --model_dir tmp/models/whisper-medium-finetuned \
  --language bn --task transcribe \
  --batch_size 8 --num_beams 1 --fp16 --limit 100
"""
