import os
import io
import json
import time
import re
import random
import jiwer
import numpy as np
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from scipy.io.wavfile import write
from pydub import AudioSegment
from dotenv import load_dotenv
import matplotlib.pyplot as plt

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

MAX_SEC = 30.0  # max allowed by API

NUM_FILES_PER_LANG = 5  # Select 5 random files per language


# ---------------- Helpers ----------------
def load_audio(file_path, target_sr=16000):
    audio = AudioSegment.from_file(file_path)
    audio = audio.set_channels(1).set_frame_rate(target_sr)
    audio_array = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
    return audio, audio_array, target_sr

def extract_segment_audio(audio, start_sec, end_sec):
    start_ms = int(start_sec * 1000)
    end_ms = int(end_sec * 1000)
    return audio[start_ms:end_ms]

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
        # try with language if provided
        transcription = client.audio.transcriptions.create(
            file=buffer,
            model=model_path,
            language=language if language else None
        )
    except Exception as e:
        if "Unsupported language" in str(e):
            print(f"⚠️ Unsupported language '{language}', retrying with auto-detect...")
            buffer.seek(0)  # reset buffer for retry
            transcription = client.audio.transcriptions.create(
                file=buffer,
                model=model_path
            )
        else:
            raise

    latency = time.time() - start
    duration = len(audio_array) / sr
    return clean_text(transcription.text.strip()), latency, duration


def load_reference(json_path):
    # Ensure file ends with .json
    if not json_path.lower().endswith(".json"):
        return "", None, []

    try:
        # Try reading the file with UTF-8, ignore invalid characters
        with open(json_path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Skip invalid JSON files
        print(f"Skipping invalid JSON: {json_path}")
        return "", None, []

    # Filter segments with non-empty text
    segments = [seg for seg in data.get("AudioChunk", {}).get("Segments", []) if seg.get("Text", "").strip()]
    if not segments:
        return "", None, []

    # Detect language from first segment if available
    lang = None
    if "PrimaryLanguage" in segments[0]:
        lang_raw = segments[0]["PrimaryLanguage"][0]
        lang = lang_raw.split("-")[0]

    # Combine all segment texts
    ref_text = clean_text(" ".join(seg["Text"] for seg in segments).strip())

    return ref_text, lang, segments


# ---------------- Evaluation ----------------
def evaluate():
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

    # Map JSONs by language (infer from folder name if PrimaryLanguage missing)
    lang_json_map = {}
    for jf in json_files:
        ref_text, lang, _ = load_reference(jf)
        if not ref_text:
            continue
        # Infer language from folder name if missing
        if not lang:
            lang = os.path.basename(os.path.dirname(jf))
        lang_json_map.setdefault(lang, []).append(jf)

    # Random selection per language
    selected_jsons = {}
    for lang, files in lang_json_map.items():
        selected_jsons[lang] = random.sample(files, min(NUM_FILES_PER_LANG, len(files)))

    for model_size, base_url in VLLM_SERVERS.items():
        print(f"\nEvaluating {model_size} ...")
        client = OpenAI(api_key="EMPTY", base_url=base_url)
        model_path = MODEL_PATHS[model_size]

        lang_results = {}

        # Combine all selected JSONs across languages for a single progress bar
        all_jsons_for_model = [(lang, jf) for lang, jfs in selected_jsons.items() for jf in jfs]

        for lang, jf in tqdm(all_jsons_for_model, desc=f"{model_size} evaluation"):
            base = os.path.splitext(os.path.basename(jf))[0]
            af = next((a for a in audio_files if os.path.splitext(os.path.basename(a))[0] == base), None)
            if not af:
                continue

            ref_text, _, segments = load_reference(jf)
            if not ref_text.strip():
                continue

            audio, audio_array, sr = load_audio(af)

            hyp_text_full = ""
            total_latency = 0.0
            total_audio_sec = 0.0

            MAX_SEC = 30.0  # max allowed by API

            for seg in segments:
                seg_audio = extract_segment_audio(audio, seg["StartTime"], seg["EndTime"])
                seg_array = np.array(seg_audio.get_array_of_samples(), dtype=np.float32) / 32768.0
                duration = len(seg_array) / sr

                if duration < 0.2:  # skip very short
                    continue

                # If segment too long, split
                if duration > MAX_SEC:
                    num_splits = int(np.ceil(duration / MAX_SEC))
                    split_size = int(len(seg_array) / num_splits)
                    for i in range(num_splits):
                        start_idx = i * split_size
                        end_idx = min((i+1) * split_size, len(seg_array))
                        sub_array = seg_array[start_idx:end_idx]
                        hyp_text, latency, dur = transcribe(client, model_path, sub_array, sr, language=lang)
                        hyp_text_full += hyp_text + " "
                        total_latency += latency
                        total_audio_sec += dur
                else:
                    hyp_text, latency, dur = transcribe(client, model_path, seg_array, sr, language=lang)
                    hyp_text_full += hyp_text + " "
                    total_latency += latency
                    total_audio_sec += dur


            if not hyp_text_full.strip():
                continue

            if lang not in lang_results:
                lang_results[lang] = {
                    "ground_truths": [],
                    "predictions": [],
                    "total_latency": 0.0,
                    "total_audio_sec": 0.0
                }

            lang_results[lang]["ground_truths"].append(ref_text.lower())
            lang_results[lang]["predictions"].append(hyp_text_full.lower())
            lang_results[lang]["total_latency"] += total_latency
            lang_results[lang]["total_audio_sec"] += total_audio_sec

        # Compute metrics
        for lang, data in lang_results.items():
            wer = jiwer.wer(data["ground_truths"], data["predictions"]) * 100
            cer = jiwer.cer(data["ground_truths"], data["predictions"]) * 100
            avg_latency = data["total_latency"] / len(data["predictions"])
            rtf = data["total_latency"] / data["total_audio_sec"] if data["total_audio_sec"] > 0 else 0

            results.append({
                "Model": model_size,
                "Language": lang,
                "WER (%)": round(wer, 2),
                "CER (%)": round(cer, 2),
                "RTF": round(rtf, 3),
                "Avg Latency (s)": round(avg_latency, 3)
            })

    # Save results
    df = pd.DataFrame(results)
    print("\n=== Evaluation Results ===")
    print(df)
    df.to_csv(OUTPUT_CSV, index=False)

    # Side-by-side tables
    wer_table = df.pivot(index="Language", columns="Model", values="WER (%)")
    cer_table = df.pivot(index="Language", columns="Model", values="CER (%)")

    print("\n=== WER Comparison Table ===")
    print(wer_table)
    print("\n=== CER Comparison Table ===")
    print(cer_table)

    # Charts
    wer_table.plot(kind="bar", figsize=(10,6), title="WER Comparison by Model")
    plt.ylabel("WER (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "wer_comparison.png"))
    plt.close()

    cer_table.plot(kind="bar", figsize=(10,6), title="CER Comparison by Model")
    plt.ylabel("CER (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cer_comparison.png"))
    plt.close()

if __name__ == "__main__":
    evaluate()
