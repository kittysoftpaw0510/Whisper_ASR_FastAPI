import os
import io
import json
import time
import re
import random
import jiwer
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from scipy.io.wavfile import write
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from pedalboard.io import AudioFile
import asyncio

load_dotenv()

# ---------------- Config ----------------
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = f"{PERSISTENT_DIR}/models"

DATASET_AUDIO_DIR = os.path.join(PERSISTENT_DIR, "dataset/evaluation/audio")
DATASET_TRANS_DIR = os.path.join(PERSISTENT_DIR, "dataset/evaluation/transcription")

OUTPUT_DIR = os.path.join(PERSISTENT_DIR, "evaluation_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "evaluation_results_multilang.csv")

VLLM_SERVERS = {
    "medium": "http://localhost:8001/v1",
    "large-v2": "http://localhost:8002/v1"
}

MODEL_PATHS = {
    "medium": f"{MODEL_DIR}/whisper-medium",
    "large-v2": f"{MODEL_DIR}/whisper-large-v2"
}

MAX_SEC = 30.0
NUM_FILES_PER_LANG = 999999 # MAX_INT to evaluate over whole dataset
BATCH_SIZE = 10  # max number of JSON files processed at once

# ---------------- Helpers ----------------
def load_audio(file_path, target_sr=16000):
    with AudioFile(file_path) as f:
        with f.resampled_to(target_sr) as resampled:
            audio_array = resampled.read(resampled.frames)
            if audio_array.ndim > 1:
                audio_array = audio_array[0]
    return audio_array.astype(np.float32), target_sr

def extract_segment_audio(audio_array, sr, start_sec, end_sec):
    start_idx = int(start_sec * sr)
    end_idx = int(end_sec * sr)
    return audio_array[start_idx:end_idx]

def clean_text(text):
    text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"<.*?>", "", text)
    return " ".join(text.split())

def transcribe(client, model_path, audio_array, sr=16000, language=None):
    if len(audio_array) == 0:
        return "", 0.0, 0.0
    buffer = io.BytesIO()
    write(buffer, sr, audio_array.astype(np.float32))
    buffer.seek(0)
    start = time.time()
    try:
        transcription = client.audio.transcriptions.create(
            file=buffer,
            model=model_path,
            language=language
        )
    except Exception as e:
        if "Unsupported language" in str(e):
            buffer.seek(0)
            transcription = client.audio.transcriptions.create(file=buffer, model=model_path)
        else:
            raise
    latency = time.time() - start
    duration = len(audio_array) / sr
    return clean_text(transcription.text.strip()), latency, duration

async def async_transcribe(client, model_path, audio_array, sr=16000, language=None):
    return await asyncio.to_thread(transcribe, client, model_path, audio_array, sr, language)

def load_reference(json_path):
    if not json_path.lower().endswith(".json"):
        return "", None, []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return "", None, []
    segments = [seg for seg in data.get("AudioChunk", {}).get("Segments", []) if seg.get("Text", "").strip()]
    if not segments:
        return "", None, []
    lang = None
    if "PrimaryLanguage" in segments[0]:
        lang_raw = segments[0]["PrimaryLanguage"][0]
        lang = lang_raw.split("-")[0]
    ref_text = clean_text(" ".join(seg["Text"] for seg in segments).strip())
    return ref_text, lang, segments

# ---------------- Async file processing ----------------
async def process_file(client, model_path, jf, audio_files, lang):
    base = os.path.splitext(os.path.basename(jf))[0]
    af = next((a for a in audio_files if os.path.splitext(os.path.basename(a))[0] == base), None)
    if not af:
        return None, lang

    ref_text, _, segments = load_reference(jf)
    if not ref_text.strip():
        return None, lang

    audio_array, sr = load_audio(af)
    hyp_text_full = ""
    total_latency = 0.0
    total_audio_sec = 0.0

    for seg in segments:
        seg_array = extract_segment_audio(audio_array, sr, seg["StartTime"], seg["EndTime"])
        duration = len(seg_array) / sr
        if duration < 0.2:
            continue

        if duration > MAX_SEC:
            num_splits = int(np.ceil(duration / MAX_SEC))
            split_size = int(len(seg_array) / num_splits)
            for i in range(num_splits):
                start_idx = i * split_size
                end_idx = min((i+1) * split_size, len(seg_array))
                sub_array = seg_array[start_idx:end_idx]
                hyp_text, latency, dur = await async_transcribe(client, model_path, sub_array, sr, language=lang)
                hyp_text_full += hyp_text + " "
                total_latency += latency
                total_audio_sec += dur
        else:
            hyp_text, latency, dur = await async_transcribe(client, model_path, seg_array, sr, language=lang)
            hyp_text_full += hyp_text + " "
            total_latency += latency
            total_audio_sec += dur

    if not hyp_text_full.strip():
        return None, lang

    return (ref_text.lower(), hyp_text_full.strip().lower(), total_latency, total_audio_sec), lang

# ---------------- Async progress wrapper ----------------
async def run_with_progress(tasks, batch_size=5, desc="Processing"):
    results = []
    total = len(tasks)

    # Global progress bar
    with tqdm(total=total, desc=f"{desc} (global)", position=0, leave=True) as global_pbar:
        for i in range(0, total, batch_size):
            batch = tasks[i:i+batch_size]

            # Per-batch progress bar
            with tqdm(total=len(batch),
                      desc=f"{desc} (batch {i//batch_size+1})",
                      position=1,
                      leave=False) as batch_pbar:

                async def wrapped(task):
                    res = await task
                    batch_pbar.update(1)   # update batch bar
                    global_pbar.update(1)  # update global bar
                    return res

                # Run all tasks in this batch concurrently
                batch_results = await asyncio.gather(*[wrapped(t) for t in batch])
                results.extend(batch_results)

    return results



# ---------------- Async evaluation ----------------
async def evaluate_async():
    results = []

    # Gather JSON and audio files
    json_files = [os.path.join(root, f)
                  for root, _, files in os.walk(DATASET_TRANS_DIR)
                  for f in files if f.endswith(".json")]
    audio_files = [os.path.join(root, f)
                   for root, _, files in os.walk(DATASET_AUDIO_DIR)
                   for f in files if f.endswith((".mp3", ".wav"))]

    if not json_files or not audio_files:
        print("No JSON or audio files found. Check paths.")
        return

    # Map JSONs by language and select subset
    lang_json_map = {}
    for jf in json_files:
        ref_text, lang, _ = load_reference(jf)
        if not ref_text:
            continue
        if not lang:
            lang = os.path.basename(os.path.dirname(jf))
        lang_json_map.setdefault(lang, []).append(jf)
    selected_jsons = {lang: random.sample(files, min(NUM_FILES_PER_LANG, len(files)))
                      for lang, files in lang_json_map.items()}

    # Evaluate each model
    for model_size, base_url in VLLM_SERVERS.items():
        print(f"\nEvaluating {model_size} ...")
        client = OpenAI(api_key="EMPTY", base_url=base_url)
        model_path = MODEL_PATHS[model_size]

        lang_results = {}
        all_jsons_for_model = [(lang, jf) for lang, jfs in selected_jsons.items() for jf in jfs]

        # Async tasks with progress
        tasks = [process_file(client, model_path, jf, audio_files, lang) for lang, jf in all_jsons_for_model]
        completed_results = await run_with_progress(tasks, batch_size=BATCH_SIZE, desc=f"{model_size} evaluation")

        for file_result, file_lang in completed_results:  # <-- unpack returned lang
            if not file_result:
                continue
            ref_text, hyp_text_full, latency, total_audio_sec = file_result
            lang_results.setdefault(file_lang, {"ground_truths": [], "predictions": [], "total_latency": 0.0, "total_audio_sec": 0.0})
            lang_results[file_lang]["ground_truths"].append(ref_text)
            lang_results[file_lang]["predictions"].append(hyp_text_full)
            lang_results[file_lang]["total_latency"] += latency
            lang_results[file_lang]["total_audio_sec"] += total_audio_sec

        # Compute metrics
        for lang, data in lang_results.items():
            wer = jiwer.wer(data["ground_truths"], data["predictions"]) * 100
            cer = jiwer.cer(data["ground_truths"], data["predictions"]) * 100
            avg_latency = data["total_latency"] / len(data["predictions"])
            rtf = data["total_latency"] / data["total_audio_sec"] if data["total_audio_sec"] > 0 else 0
            results.append([model_size, lang, round(wer, 2), round(cer, 2), round(rtf, 3), round(avg_latency, 3)])

    # Convert results to numpy array
    results_np = np.array(results, dtype=object)

    # Save to CSV
    header = ["Model", "Language", "WER (%)", "CER (%)", "RTF", "Avg Latency (s)"]
    np.savetxt(OUTPUT_CSV, results_np, delimiter=",", fmt="%s", header=",".join(header), comments="")

    # Pretty print
    print("\n=== Evaluation Results ===")
    col_widths = [max(len(str(row[i])) for row in results_np) if results_np.size > 0 else len(h)
                  for i, h in enumerate(header)]
    col_widths = [max(col_widths[i], len(header[i])) for i in range(len(header))]
    header_row = " | ".join([header[i].ljust(col_widths[i]) for i in range(len(header))])
    print(header_row)
    print("-" * len(header_row))
    for row in results_np:
        print(" | ".join([str(row[i]).ljust(col_widths[i]) for i in range(len(header))]))

    # Optional: WER/CER pivot tables for plotting
    languages = np.unique(results_np[:, 1])
    models = np.unique(results_np[:, 0])
    wer_table = np.zeros((len(languages), len(models)))
    cer_table = np.zeros((len(languages), len(models)))
    for i, lang in enumerate(languages):
        for j, model in enumerate(models):
            mask = (results_np[:, 0] == model) & (results_np[:, 1] == lang)
            if np.any(mask):
                wer_table[i, j] = results_np[mask, 2].astype(float)
                cer_table[i, j] = results_np[mask, 3].astype(float)

    # Plot WER
    plt.figure(figsize=(10, 6))
    for j, model in enumerate(models):
        plt.bar(np.arange(len(languages)) + j * 0.2, wer_table[:, j], width=0.2, label=model)
    plt.xticks(np.arange(len(languages)) + 0.2, languages, rotation=45)
    plt.ylabel("WER (%)")
    plt.title("WER Comparison by Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "wer_comparison.png"))
    plt.close()

    # Plot CER
    plt.figure(figsize=(10, 6))
    for j, model in enumerate(models):
        plt.bar(np.arange(len(languages)) + j * 0.2, cer_table[:, j], width=0.2, label=model)
    plt.xticks(np.arange(len(languages)) + 0.2, languages, rotation=45)
    plt.ylabel("CER (%)")
    plt.title("CER Comparison by Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cer_comparison.png"))
    plt.close()

# ---------------- Run async evaluation ----------------
if __name__ == "__main__":
    asyncio.run(evaluate_async())
