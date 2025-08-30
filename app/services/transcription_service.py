import asyncio
import os
import time
import torch
from collections import deque
from dotenv import load_dotenv
import re
import numpy as np
from pydub import AudioSegment

from app.utils.model.model_download import ensure_download_models
from vllm import LLM, SamplingParams

load_dotenv()

# ------------------- Paths -------------------
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = os.path.join(PERSISTENT_DIR, "models")
TEMP_FILE_DIR = "temp_files"
os.makedirs(TEMP_FILE_DIR, exist_ok=True)

# ------------------- Device -------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_GPUS = torch.cuda.device_count()
print("Available GPUs:", NUM_GPUS)
torch.cuda.empty_cache()
print("✅ vLLM available: using Whisper with vLLM backend")

# ------------------- Helper Functions -------------------
def preprocess_audio_array(input_file, target_sr=16000):
    """Load audio and convert to mono 16kHz float16 array."""
    audio = AudioSegment.from_file(input_file)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(target_sr)
    audio_array = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
    return audio_array.astype(np.float16), target_sr

def fixed_chunking(audio_array, sr, chunk_sec=20, overlap_sec=1.0):
    chunk_samples = int(chunk_sec * sr)
    overlap_samples = int(overlap_sec * sr)
    chunks = []
    start = 0
    while start < len(audio_array):
        end = min(start + chunk_samples, len(audio_array))
        chunks.append(audio_array[start:end])
        if end == len(audio_array):
            break  # exit if we reached the end
        start = end - overlap_samples
        if start < 0:
            start = 0
    return chunks


def clean_whisper_output(raw_text):
    cleaned = re.sub(r"<\|.*?\|>", "", raw_text)
    return " ".join(cleaned.split())

def merge_transcripts(transcripts, overlap_words=10):
    """Merge chunked transcripts avoiding duplicated words from overlap."""
    merged = []
    prev_words = []
    for text in transcripts:
        words = text.split()
        if prev_words:
            overlap_len = min(overlap_words, len(words))
            if words[:overlap_len] == prev_words[-overlap_len:]:
                words = words[overlap_len:]
        merged.append(" ".join(words))
        prev_words = words
    return "\n".join(merged)

# ------------------- Transcription Service -------------------
class TranscriptionService:
    def __init__(self, batch_size=4, batch_interval=0.2):
        self.models = {}
        self.MODEL_SIZES = ["medium", "large-v2"]
        self.MODEL_PATHS = {name: os.path.join(MODEL_DIR, f"whisper-{name}") for name in self.MODEL_SIZES}
        ensure_download_models(self.MODEL_SIZES)
        self.load_vllm_models()

        self.batch_queue = deque()
        self.batch_size = batch_size
        self.batch_interval = batch_interval
        self.loop = asyncio.get_event_loop()
        self.loop.create_task(self._batch_worker())

        self.device = DEVICE

    def load_vllm_models(self):
        gpu_devices = [f"cuda:{i}" for i in range(NUM_GPUS)] if NUM_GPUS > 0 else [DEVICE]
        for i, name in enumerate(self.MODEL_SIZES):
            local_model_path = self.MODEL_PATHS[name]
            if not os.path.exists(local_model_path):
                raise FileNotFoundError(f"Local Whisper model not found: {local_model_path}")
            device = gpu_devices[i % len(gpu_devices)] if NUM_GPUS > 0 else DEVICE
            llm = LLM(
                model=local_model_path,
                max_model_len=448,
                limit_mm_per_prompt={"audio": 1},
                tensor_parallel_size=1,
                gpu_memory_utilization=0.9,
                device=device
            )
            self.models[name] = {"llm": llm}
            print(f"✅ Loaded {name} with vLLM on {NUM_GPUS} GPUs")

    async def transcribe(self, file, model_size="medium"):
        print("LOG: Transcribing audio...")
        temp_file = f"{TEMP_FILE_DIR}/uploaded_{time.time()}.wav"
        audio_bytes = await file.read()
        with open(temp_file, "wb") as f:
            f.write(audio_bytes)

        print("LOG: Preprocessing audio...")
        audio_array, sr = preprocess_audio_array(temp_file)

        print("LOG: Chunking audio...")
        audio_chunks = fixed_chunking(audio_array, sr)
        print(f"LOG: {len(audio_chunks)} chunks created.")

        futures = []
        for chunk in audio_chunks:
            fut = self.loop.create_future()
            self.batch_queue.append((chunk, sr, model_size, fut))
            futures.append(fut)

        results = await asyncio.gather(*futures)
        cleaned_chunks = [clean_whisper_output(res["text"]) for res in results if res["success"]]
        merged_text = merge_transcripts(cleaned_chunks)

        os.remove(temp_file)
        return {"success": True, "text": merged_text, "error": None}

    async def _batch_worker(self):
        while True:
            if not self.batch_queue:
                await asyncio.sleep(self.batch_interval)
                continue
            batch = []
            futures = []
            while self.batch_queue and len(batch) < self.batch_size:
                item = self.batch_queue.popleft()
                audio_array, sr, model_size, fut = item
                batch.append((audio_array, sr, model_size))
                futures.append(fut)
            results = await self._process_batch(batch)
            for fut, res in zip(futures, results):
                if not fut.done():
                    fut.set_result(res)

    async def _process_batch(self, batch):
        responses = []
        model_batches = {}
        for audio_array, sr, model_size in batch:
            model_batches.setdefault(model_size, []).append((audio_array, sr))
        for model_size, audio_chunks in model_batches.items():
            llm = self.models[model_size]["llm"]
            prompts = []
            for audio_array, sr in audio_chunks:
                prompts.append({
                    "prompt": "<|startoftranscript|>",
                    "multi_modal_data": {"audio": (audio_array, sr)},
                })
            if not prompts:
                continue
            sampling_params = SamplingParams(temperature=0, top_p=1.0, max_tokens=200)
            try:
                outputs = llm.generate(prompts, sampling_params)
                for out in outputs:
                    text = out.outputs[0].text
                    responses.append({"success": True, "text": text, "error": None})
            except Exception as e:
                for _ in prompts:
                    responses.append({"success": False, "text": None, "error": str(e)})
        return responses
