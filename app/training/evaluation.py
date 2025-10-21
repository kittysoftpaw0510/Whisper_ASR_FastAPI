# app/training/evaluation.py

import os
import io
import re
import json
import sys
import time
import asyncio
import logging
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import unicodedata

import numpy as np
import jiwer
from tqdm import tqdm

import torch  # used to enumerate GPUs and enable TF32 fast paths
from pedalboard.io import AudioFile  # for cheap duration probing

from app.services.transcription_service import TranscriptionService
from app.utils.chunker import Chunker  # your VAD chunker

# Unbuffered stdout for consistent prints with tqdm
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("PYTHONUNBUFFERED", "1")

# (optional) small matmul speedup on Ampere+
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

logging.getLogger().setLevel(logging.WARNING)
log = logging.getLogger("eval")
logging.getLogger("TranscriptionService").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

# ---------------- Config ----------------
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
DATASET_AUDIO_DIR  = os.path.join(PERSISTENT_DIR, "dataset/evaluation/audio")
DATASET_TRANS_DIR  = os.path.join(PERSISTENT_DIR, "dataset/evaluation/transcription")

# Preprocessed (16k, VAD) cache
PREPROC_DIR        = os.path.join(PERSISTENT_DIR, "evaluation_preprocessed_vad16k")
os.makedirs(PREPROC_DIR, exist_ok=True)

OUTPUT_DIR         = os.path.join(PERSISTENT_DIR, "evaluation_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Evaluate models sequentially (one-by-one)
EVALUATION_MODEL_SIZES        = os.getenv("EVALUATION_MODEL_SIZES", "medium,large-v2").split(",")
NUM_FILES_PER_LANG = int(os.getenv("NUM_FILES_PER_LANG", "999_999"))

# Transcription concurrency (network side)
FILES_INFLIGHT     = int(os.getenv("FILES_INFLIGHT", "8"))      # concurrent files being transcribed
CHUNKS_INFLIGHT    = int(os.getenv("CHUNKS_INFLIGHT", "32"))    # concurrent chunk requests overall

# VAD preprocess params (chunk_size MUST be < 30s)
VAD_CHUNK_SEC_REQ  = float(os.getenv("VAD_CHUNK_SEC", "29.0"))
VAD_CHUNK_SEC      = min(VAD_CHUNK_SEC_REQ, 29.0 - 1e-3)

# Multi-GPU VAD: comma-sep GPU ids, or auto-detect all available
VAD_GPU_IDS_ENV    = os.getenv("VAD_GPU_IDS", "").strip()
VAD_ONSET          = float(os.getenv("VAD_ONSET", "0.500"))
VAD_OFFSET         = float(os.getenv("VAD_OFFSET", "0.363"))
VAD_WORKERS_PER_GPU = int(os.getenv("VAD_WORKERS_PER_GPU", "3"))

# Normalization toggles
STRIP_DIACRITICS = os.getenv("STRIP_DIACRITICS", "1").strip() not in {"0", "false", "False"}

# Languages without whitespace; WER computed at char-level for these
NO_SPACE_LANGS = {"Japanese", "Chinese", "Thai", "Lao", "Khmer", "Burmese", "Tibetan"}

# ---------------- Helpers ----------------
TAG_RE = re.compile(r"<\|.*?\|>")

def remove_tags(s: Optional[str]) -> str:
    return TAG_RE.sub("", s or "")

def unicode_nfkc_casefold(s: str) -> str:
    # Normalize (NFKC) then casefold to handle Unicode case-insensitive matching
    return unicodedata.normalize("NFKC", s).casefold()

def strip_diacritics(s: str) -> str:
    if not STRIP_DIACRITICS:
        return s
    # Decompose then drop combining marks
    decomp = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in decomp if unicodedata.category(ch) != "Mn")

def remove_punct_keep_space(s: str) -> str:
    # Remove all characters in Unicode punctuation categories
    return "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))

def squeeze_spaces(s: str) -> str:
    return " ".join(s.split())

def normalize_for_eval(text: str, lang: Optional[str]) -> str:
    """
    Strong, multilingual-safe normalization:
      - remove special tags
      - NFKC + casefold
      - optional diacritic stripping
      - remove punctuation (unicode categories 'P*')
      - normalize whitespace
      - special handling for no-space languages
    """
    t = remove_tags(text or "")
    t = unicode_nfkc_casefold(t)
    t = strip_diacritics(t)
    # For no-space languages, we remove spaces entirely to avoid spurious space penalties
    if lang in NO_SPACE_LANGS:
        # Remove punctuation and spaces
        t = remove_punct_keep_space(t)
        t = t.replace(" ", "")
        # Also remove other common separators (just in case)
        t = "".join(ch for ch in t if not unicodedata.category(ch).startswith("Z"))
        return t
    else:
        t = remove_punct_keep_space(t)
        t = squeeze_spaces(t)
        return t

def robust_load_json(path: str) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            b = f.read()
    except Exception as e:
        log.warning(f"[skip] cannot read file: {path} ({e})")
        return None

    def try_dec(enc: str, ignore_errors: bool = False) -> Optional[dict]:
        try:
            txt = b.decode(enc, errors="ignore" if ignore_errors else "strict").strip()
            return json.loads(txt)
        except Exception:
            return None

    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        obj = try_dec(enc, ignore_errors=False)
        if obj is not None:
            return obj
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        obj = try_dec(enc, ignore_errors=True)
        if obj is not None:
            return obj

    # NDJSON fallback
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            txt = b.decode(enc, errors="ignore")
            for line in txt.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and "AudioChunk" in obj:
                        return obj
                except Exception:
                    continue
        except Exception:
            continue

    log.warning(f"[skip] JSON parse failed: {path}")
    return None

def read_reference(json_path: str) -> Optional[str]:
    obj = robust_load_json(json_path)
    if not isinstance(obj, dict):
        return None
    segs = [s for s in obj.get("AudioChunk", {}).get("Segments", []) if (s.get("Text") or "").strip()]
    text = " ".join(s["Text"] for s in segs) if segs else None
    return text

def read_file_bytes(path: str) -> Optional[bytes]:
    try:
        with open(path, "rb", buffering=1024 * 1024) as f:
            return f.read()
    except Exception as e:
        log.warning(f"[skip] cannot read audio: {path} ({e})")
        return None

def duration_sec(path: str) -> float:
    try:
        with AudioFile(path) as f:
            return float(f.frames) / float(f.samplerate or 1.0)
    except Exception:
        return 0.0

class InMemoryUpload:
    def __init__(self, b: bytes): self._b = b
    async def read(self) -> bytes:  return self._b

@dataclass
class FileJob:
    lang: str                 # name from JSON folder (e.g., "Hindi")
    lang_code: Optional[str]  # ISO-639-1 from audio path (e.g., "hi")
    base: str
    ref: str                  # raw reference (not normalized yet)
    audio_path: str
    size_bytes: int

@dataclass
class PreprocIndex:
    lang: str
    lang_code: Optional[str]
    base: str
    ref: str                  # raw reference (not normalized yet)
    chunks: List[str]   # ordered chunk .wav paths

def merge_transcripts(transcripts: List[str], overlap_words: int = 10) -> str:
    out, prev_words = [], []
    for text in transcripts:
        words = text.split()
        if prev_words:
            k = min(overlap_words, len(words), len(prev_words))
            if k > 0 and words[:k] == prev_words[-k:]:
                words = words[k:]
        out.append(" ".join(words))
        prev_words = words
    return "\n".join(out)

def char_tokenize(s: str) -> str:
    return " ".join(list(s))

def extract_lang_code_from_audio_path(audio_file_path: str) -> Optional[str]:
    """
    Expect: .../evaluation/audio/Hindi-hi/chunks/xxx.mp3  -> returns 'hi'
    Accept 2-3 letter codes, optionally with region (xx-YY) -> returns primary xx
    """
    try:
        lang_dir = os.path.basename(os.path.dirname(os.path.dirname(audio_file_path)))
        if "-" in lang_dir:
            suffix = lang_dir.split("-")[-1].lower()
            if re.fullmatch(r"[a-z]{2,3}(-[a-z]{2})?", suffix):
                return suffix.split("-")[0]
    except Exception:
        pass
    return None

# ---------------- Scan & match ----------------
def find_jobs() -> Tuple[List[FileJob], int, int]:
    json_files = [os.path.join(r, f)
                  for r,_,fs in os.walk(DATASET_TRANS_DIR)
                  for f in fs if f.endswith(".json")]
    audio_files = [os.path.join(r, f)
                   for r,_,fs in os.walk(DATASET_AUDIO_DIR)
                   for f in fs if f.lower().endswith((".mp3",".wav",".flac",".m4a",".ogg",".aac"))]

    if not json_files or not audio_files:
        raise RuntimeError("No JSON or audio files found. Check paths.")

    # index audio by base -> (path, size, iso_code)
    audio_index: Dict[str, Tuple[str,int,Optional[str]]] = {}
    for p in audio_files:
        base = os.path.splitext(os.path.basename(p))[0]
        try: sz = os.path.getsize(p)
        except: sz = 0
        code = extract_lang_code_from_audio_path(p)
        audio_index[base] = (p, sz, code)

    by_lang: Dict[str, List[Tuple[str,str,int]]] = {}
    json_meta: Dict[str, Tuple[str,str]] = {}
    for jf in json_files:
        base = os.path.splitext(os.path.basename(jf))[0]
        if base not in audio_index:
            continue
        lang = os.path.basename(os.path.dirname(jf))  # e.g., "Hindi"
        ap, sz, _ = audio_index[base]
        by_lang.setdefault(lang, []).append((base, ap, sz))
        json_meta[base] = (lang, jf)

    selected: List[Tuple[str,str,int]] = []
    for lang, arr in by_lang.items():
        arr.sort(key=lambda x: x[2], reverse=True)
        take = arr[:min(NUM_FILES_PER_LANG, len(arr))]
        selected.extend(take)

    # Largest first overall
    selected.sort(key=lambda x: x[2], reverse=True)

    jobs: List[FileJob] = []
    for base, ap, sz in selected:
        lang, jf = json_meta[base]
        ref = read_reference(jf)
        if not ref:
            continue
        _, _, code = audio_index[base]
        jobs.append(FileJob(
            lang=lang, lang_code=code, base=base, ref=ref, audio_path=ap, size_bytes=sz
        ))
    return jobs, len(audio_files), len(json_files)

# ---------------- VAD GPU discovery ----------------
def _list_vad_devices() -> List[str]:
    """
    Returns list of device strings to use for VAD workers.
    Uses VAD_GPU_IDS env if set; otherwise enumerates all CUDA devices.
    Falls back to CPU if no CUDA.
    """
    if VAD_GPU_IDS_ENV:
        ids = [s.strip() for s in VAD_GPU_IDS_ENV.split(",") if s.strip() != ""]
        devs = [f"cuda:{i}" if i != "cpu" else "cpu" for i in ids]
        return devs or (["cpu"])
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return [f"cuda:{i}" for i in range(n)] if n > 0 else ["cpu"]
    return ["cpu"]

# ---------------- Phase 1: Preprocess ALL with VAD (multi-GPU) ----------------
def preprocess_to_disk_vad_multi_gpu(jobs: List[FileJob]) -> List[PreprocIndex]:
    devices = _list_vad_devices()
    print(f"VAD devices: {devices} | workers/GPU={VAD_WORKERS_PER_GPU}")
    if not devices:
        devices = ["cpu"]

    _tls = threading.local()

    def _list_wavs(out_dir: str) -> List[str]:
        try:
            files = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.lower().endswith(".wav")]
            files.sort()
            return files
        except Exception:
            return []

    def _process_one(dev: str, job: FileJob) -> PreprocIndex:
        out_dir = os.path.join(PREPROC_DIR, job.lang, job.base)
        os.makedirs(out_dir, exist_ok=True)

        # Fast-path: reuse cached chunks if they exist
        cached = _list_wavs(out_dir)
        if cached:
            return PreprocIndex(job.lang, job.lang_code, job.base, job.ref, cached)

        # Otherwise run VAD once
        ch = getattr(_tls, "chunker", None)
        ch_dev = getattr(_tls, "device", None)
        if ch is None or ch_dev != dev:
            _tls.chunker = Chunker(device=dev, vad_onset=VAD_ONSET, vad_offset=VAD_OFFSET)
            _tls.device = dev
            ch = _tls.chunker

        ch.temp_dir = out_dir
        chunk_paths: List[str] = []
        try:
            cs = VAD_CHUNK_SEC  # < 30s
            with torch.inference_mode():
                for (chunk_path, start_t, end_t) in ch.vad_chunks(
                    job.audio_path, chunk_size=cs, clean_after=False
                ):
                    chunk_paths.append(chunk_path)
        except Exception as e:
            log.warning(f"[VAD fail @ {dev}] {job.base}: {e}")

        chunk_paths.sort()
        return PreprocIndex(job.lang, job.lang_code, job.base, job.ref, chunk_paths)

    # ---- scheduling ----
    executors: Dict[str, ThreadPoolExecutor] = {
        dev: ThreadPoolExecutor(max_workers=VAD_WORKERS_PER_GPU) for dev in devices
    }

    futures = []
    for i, job in enumerate(jobs):
        dev = devices[i % len(devices)]
        futures.append(executors[dev].submit(_process_one, dev, job))

    indices_all: List[PreprocIndex] = []
    with tqdm(total=len(futures),
              desc=f"1/2 Preprocess (VAD→16k→chunks<{30}s) [multi-GPU x{VAD_WORKERS_PER_GPU}]",
              dynamic_ncols=True, file=sys.stdout, leave=True) as pbar:
        for fu in as_completed(futures):
            try:
                idx = fu.result()
                indices_all.append(idx)
            except Exception as e:
                log.warning(f"[VAD worker error] {e}")
            finally:
                pbar.update(1)

    for ex in executors.values():
        ex.shutdown(wait=True)

    # Optional: manifest
    try:
        man = os.path.join(PREPROC_DIR, "manifest.jsonl")
        with open(man, "w", encoding="utf-8") as f:
            for idx in indices_all:
                f.write(json.dumps({
                    "lang": idx.lang, "lang_code": idx.lang_code,
                    "base": idx.base, "ref": idx.ref, "chunks": idx.chunks
                }, ensure_ascii=False) + "\n")
        print(f"Preproc manifest: {man}")
    except Exception:
        pass

    return indices_all


# ---------------- Phase 2: Transcribe preprocessed chunks ----------------
async def transcribe_from_preprocessed(
    service: TranscriptionService,
    model_size: str,
    index: PreprocIndex,
    chunk_sem: asyncio.Semaphore,
) -> Tuple[PreprocIndex, bool, str, float, float, int]:
    """
    Returns:
      index, ok, merged_text, sum_chunk_durations, sum_chunk_latencies, count_latencies
    """
    if not index.chunks:
        return index, False, "", 0.0, 0.0, 0

    async def _one(path: str):
        try:
            async with chunk_sem:
                dur = await asyncio.to_thread(duration_sec, path)
                b = await asyncio.to_thread(read_file_bytes, path)
                if not b:
                    return "", dur, 0.0

                up = InMemoryUpload(b)
                t0 = time.perf_counter()
                r = await service.transcribe(
                    up,
                    model_size=model_size,
                    language=index.lang_code,   # 'hi','ja','bn', ...
                    process_audio=False,
                    task="transcribe",          # ensure no translation
                )
                lat = time.perf_counter() - t0

                if r and r.get("success"):
                    # keep raw hypothesis; normalization happens later
                    return (remove_tags(r.get("text") or ""), dur, lat)
                return "", dur, lat
        except Exception:
            return "", 0.0, 0.0

    tasks = [asyncio.create_task(_one(p)) for p in index.chunks]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    texts: List[str] = []
    dur_sum, lat_sum, lat_cnt = 0.0, 0.0, 0
    for res in results:
        if isinstance(res, tuple) and len(res) == 3:
            txt, dur, lat = res
            dur_sum += float(dur)
            if lat > 0:
                lat_sum += float(lat)
                lat_cnt += 1
            if txt:
                texts.append(txt)

    if not texts:
        return index, False, "", dur_sum, lat_sum, lat_cnt

    return index, True, merge_transcripts(texts, overlap_words=10), dur_sum, lat_sum, lat_cnt

# ---------------- Metrics helpers ----------------

def _lists_for_jiwer(
    refs: List[str],
    hyps: List[str],
    lang: Optional[str]
) -> Tuple[List[str], List[str], bool]:
    """
    Prepare reference and hypothesis lists for jiwer.

    Returns:
      refs_prep, hyps_prep, wer_char_level
    """
    # Normalize per item with language-aware rules
    refs_norm = [normalize_for_eval(r, lang) for r in refs]
    hyps_norm = [normalize_for_eval(h, lang) for h in hyps]

    # For no-space languages, WER is computed at character level (tokenized into space-separated chars)
    if lang in NO_SPACE_LANGS:
        refs_tok = [char_tokenize(x) for x in refs_norm]
        hyps_tok = [char_tokenize(x) for x in hyps_norm]
        return refs_tok, hyps_tok, True

    # Otherwise, use the (space-delimited) normalized text directly
    return refs_norm, hyps_norm, False

def compute_wer_cer(
    refs: List[str],
    hyps: List[str],
    lang: Optional[str]
) -> Tuple[float, float]:
    """
    Computes WER and CER with robust normalization and language-aware rules.
    Returns WER (%), CER (%)
    """
    if not refs:
        return float("nan"), float("nan")

    refs_prep, hyps_prep, wer_char_level = _lists_for_jiwer(refs, hyps, lang)

    # WER
    wer = jiwer.wer(refs_prep, hyps_prep) * 100.0

    # CER: always truly character-level, with spaces removed for no-space languages
    if lang in NO_SPACE_LANGS:
        # Remove all whitespace to avoid space penalties
        refs_char = ["".join(x.split()) for x in refs_prep]
        hyps_char = ["".join(x.split()) for x in hyps_prep]
        cer = jiwer.cer(refs_char, hyps_char) * 100.0
    else:
        cer = jiwer.cer(refs_prep, hyps_prep) * 100.0

    return wer, cer

def nan_guard_round(x: float, nd: int):
    return (round(x, nd) if x == x else "-")

# ---------------- Orchestrator ----------------
async def evaluate_async(model_sizes = EVALUATION_MODEL_SIZES):
    # (0) Scan & match
    jobs, total_audio_files, total_json_files = find_jobs()
    print(f"Found audio files: {total_audio_files} | reference JSONs: {total_json_files}")
    print(f"Selected for eval: {len(jobs)} files (NUM_FILES_PER_LANG={NUM_FILES_PER_LANG}, size-desc)")
    if not jobs:
        print("No usable jobs after matching basename & refs.")
        return

    # (1) Preprocess ALL with VAD across all GPUs
    indices = preprocess_to_disk_vad_multi_gpu(jobs)

    # (2) Evaluate models ONE BY ONE
    all_rows = []

    for model_size in model_sizes:
        print(f"\nTranscribing model: {model_size} (sequential; exclusive)", flush=True)
        service = TranscriptionService()  # fresh instance per model
        chunk_sem = asyncio.Semaphore(CHUNKS_INFLIGHT)
        file_sem  = asyncio.Semaphore(FILES_INFLIGHT)

        async def _one_index(idx: PreprocIndex):
            async with file_sem:
                try:
                    return await transcribe_from_preprocessed(service, model_size, idx, chunk_sem)
                except Exception as e:
                    return idx, False, f"__ERR__:{e!r}", 0.0, 0.0, 0

        tasks = [asyncio.create_task(_one_index(idx)) for idx in indices]

        # Accumulators per language
        lang_acc: Dict[str, Dict[str, List[str] or float or int]] = {}
        failures = 0

        with tqdm(total=len(indices),
                  desc=f"{model_size} (transcribing VAD-preprocessed)",
                  dynamic_ncols=True,
                  leave=True,
                  file=sys.stdout) as pbar:
            for fut in asyncio.as_completed(tasks):
                try:
                    idx, ok, hyp, dur_sum, lat_sum, lat_cnt = await fut
                except Exception as e:
                    failures += 1
                    print(f"[{model_size}] task crashed: {e!r}", flush=True)
                    pbar.update(1)
                    continue

                agg = lang_acc.setdefault(idx.lang, {
                    "refs": [], "hyps": [],
                    "dur": 0.0, "lat_sum": 0.0, "lat_cnt": 0
                })

                # always accumulate timing (reflects real load even if some files fail)
                agg["dur"] += float(dur_sum)
                agg["lat_sum"] += float(lat_sum)
                agg["lat_cnt"] += int(lat_cnt)

                if ok:
                    agg["refs"].append(idx.ref)
                    agg["hyps"].append(hyp)
                else:
                    failures += 1
                    if isinstance(hyp, str) and hyp.startswith("__ERR__:"):
                        print(f"[{model_size}] {idx.base} failed: {hyp[8:]}", flush=True)

                pbar.update(1)

        ok_files = sum(len(v["refs"]) for v in lang_acc.values())
        print(f"Evaluating finished... (model={model_size}, ok={ok_files}, fail={failures})", flush=True)

        # summarize per language
        rows = []
        # Global accumulators for ALL row (micro-averaged via jiwer on concatenated lists)
        all_refs_all_langs: List[str] = []
        all_hyps_all_langs: List[str] = []
        total_dur = 0.0
        total_lat_sum = 0.0
        total_lat_cnt = 0

        for lang, d in lang_acc.items():
            refs, hyps = d["refs"], d["hyps"]
            dur = d["dur"]
            lat_sum = d["lat_sum"]
            lat_cnt = d["lat_cnt"]

            if refs:
                wer, cer = compute_wer_cer(refs, hyps, lang)
            else:
                wer = cer = float("nan")

            rtf = (lat_sum / dur) if dur > 0 else float("nan")
            avg_lat = (lat_sum / lat_cnt) if lat_cnt > 0 else float("nan")

            rows.append([
                model_size, lang,
                nan_guard_round(wer, 2),
                nan_guard_round(cer, 2),
                nan_guard_round(rtf, 3),
                nan_guard_round(avg_lat, 3),
            ])

            # Accumulate for ALL row using normalized text with language-aware normalization
            refs_norm = [normalize_for_eval(r, lang) for r in refs]
            hyps_norm = [normalize_for_eval(h, lang) for h in hyps]
            all_refs_all_langs.extend(refs_norm)
            all_hyps_all_langs.extend(hyps_norm)
            total_dur += float(dur)
            total_lat_sum += float(lat_sum)
            total_lat_cnt += int(lat_cnt)

        # ALL (micro) row across all languages
        if all_refs_all_langs:
            # For ALL, we compute word-level WER over normalized strings as-is.
            # This naturally mixes languages; for no-space languages, spaces were removed in normalization,
            # so ALL-wer is well-defined.
            all_wer = jiwer.wer(all_refs_all_langs, all_hyps_all_langs) * 100.0
            # CER at character level over normalized text
            all_cer = jiwer.cer(all_refs_all_langs, all_hyps_all_langs) * 100.0
            all_rtf = (total_lat_sum / total_dur) if total_dur > 0 else float("nan")
            all_avg_lat = (total_lat_sum / total_lat_cnt) if total_lat_cnt > 0 else float("nan")

            rows.append([
                model_size, "ALL",
                nan_guard_round(all_wer, 2),
                nan_guard_round(all_cer, 2),
                nan_guard_round(all_rtf, 3),
                nan_guard_round(all_avg_lat, 3),
            ])

        all_rows.extend(rows)

        if rows:
            model_csv = os.path.join(OUTPUT_DIR, f"evaluation_results_{model_size}.csv")
            header = ["Model", "Language", "WER (%)", "CER (%)", "RTF", "Avg Latency (s)"]
            widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i, h in enumerate(header)]
            print("\nResults", flush=True)
            print(" | ".join(h.ljust(widths[i]) for i, h in enumerate(header)), flush=True)
            print("-" * (sum(widths) + 3 * (len(header) - 1)), flush=True)
            for r in rows:
                print(" | ".join(str(r[i]).ljust(widths[i]) for i in range(len(header))), flush=True)

            # save CSV with UTF-8 and headers
            results_np = np.array(rows, dtype=object)
            np.savetxt(model_csv, results_np, delimiter=",", fmt="%s",
                       header=",".join(header), comments="")
            print(f"\nSaved: {model_csv}", flush=True)
        else:
            print(f"[{model_size}] No successful files for this model.", flush=True)

    # Optionally, save a combined file across models
    if all_rows:
        combined_csv = os.path.join(OUTPUT_DIR, "evaluation_results_all_models.csv")
        header = ["Model", "Language", "WER (%)", "CER (%)", "RTF", "Avg Latency (s)"]
        results_np = np.array(all_rows, dtype=object)
        np.savetxt(combined_csv, results_np, delimiter=",", fmt="%s",
                   header=",".join(header), comments="")
        print(f"\nSaved combined: {combined_csv}", flush=True)


# Standalone
if __name__ == "__main__":
    try:
        asyncio.run(evaluate_async())
    except KeyboardInterrupt:
        sys.exit(130)
