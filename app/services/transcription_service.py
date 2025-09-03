import asyncio
import io
import numpy as np
import re
import os
import time
from collections import deque
from dotenv import load_dotenv
from openai import OpenAI
from scipy.io.wavfile import write

from pedalboard.io import AudioFile

load_dotenv()

# ------------------- Paths -------------------
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = f"{PERSISTENT_DIR}/models"  # whisper-medium & whisper-large-v2

# ------------------- vLLM OpenAI API endpoints -------------------
VLLM_SERVERS = {
    "medium": "http://localhost:8001/v1",   # medium model server
    "large-v2": "http://localhost:8002/v1"  # large model server
}


def preprocess_audio_array(input_file, target_sr=16000):
    with AudioFile(input_file) as f:
        # Resample audio
        with f.resampled_to(target_sr) as resampled:
            # Read all samples
            audio = resampled.read(resampled.frames)  # use resampled.frames instead of duration*samplerate
            
            if audio.ndim > 1:
                audio = audio[0]
            
            # Already float32 in [-1,1]
            return audio.astype(np.float32), target_sr


def fixed_chunking(audio_array, sr, chunk_sec=20, overlap_sec=1.0):
    chunk_samples = int(chunk_sec * sr)
    overlap_samples = int(overlap_sec * sr)
    chunks = []
    start = 0
    while start < len(audio_array):
        end = min(start + chunk_samples, len(audio_array))
        chunks.append(audio_array[start:end])
        if end == len(audio_array):
            break
        start = end - overlap_samples
        if start < 0:
            start = 0
    return chunks

def clean_whisper_output(raw_text):
    return " ".join(re.sub(r"<\|.*?\|>", "", raw_text).split())

def merge_transcripts(transcripts, overlap_words=10):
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
        self.batch_queue = deque()
        self.batch_size = batch_size
        self.batch_interval = batch_interval
        self.loop = asyncio.get_event_loop()
        self.loop.create_task(self._batch_worker())

        # Use the OpenAI client for each server
        self.clients = {
            model_size: OpenAI(api_key="EMPTY", base_url=url)
            for model_size, url in VLLM_SERVERS.items()
        }

        # Map model_size to local model path
        self.model_paths = {
            "medium": "tmp/models/whisper-medium",
            "large-v2": "tmp/models/whisper-large-v2"
        }

    async def transcribe(self, file, model_size="medium", language=None):
        if model_size not in self.clients:
            raise ValueError(f"Invalid model_size: {model_size}, choose from {list(self.clients.keys())}")

        audio_bytes = await file.read()
        audio_array, sr = preprocess_audio_array(io.BytesIO(audio_bytes))

        audio_chunks = fixed_chunking(audio_array, sr)

        futures = []
        for chunk in audio_chunks:
            fut = self.loop.create_future()
            self.batch_queue.append((chunk, sr, model_size, language, fut))
            futures.append(fut)

        results = await asyncio.gather(*futures)
        cleaned_chunks = [clean_whisper_output(r["text"]) for r in results if r["success"]]
        merged_text = merge_transcripts(cleaned_chunks)
        return {"success": True, "text": merged_text, "error": None}

    async def _batch_worker(self):
        while True:
            if not self.batch_queue:
                await asyncio.sleep(self.batch_interval)
                continue

            batch, futures, model_sizes, languages = [], [], [], []

            while self.batch_queue and len(batch) < self.batch_size:
                chunk, sr, model_size, language, fut = self.batch_queue.popleft()
                batch.append((chunk, sr))
                futures.append(fut)
                model_sizes.append(model_size)
                languages.append(language)

            results = await self._process_batch(batch, model_sizes, languages)
            for fut, res in zip(futures, results):
                if not fut.done():
                    fut.set_result(res)

    async def _process_batch(self, batch, model_sizes, languages):
        responses = []
        loop = asyncio.get_running_loop()

        for (audio_array, sr), model_size, language in zip(batch, model_sizes, languages):
            buffer = io.BytesIO()
            write(buffer, sr, audio_array.astype(np.float32))
            buffer.seek(0)
            client = self.clients[model_size]
            model_path = self.model_paths[model_size]  # <-- use full path

            try:
                # Run the blocking call in thread pool for async safety
                transcription = await loop.run_in_executor(
                    None,
                    lambda: client.audio.transcriptions.create(
                        file=buffer,
                        model=model_path,
                        language=language
                    )
                )
                responses.append({"success": True, "text": transcription.text, "error": None})
            except Exception as e:
                responses.append({"success": False, "text": None, "error": str(e)})

        return responses

    def shutdown(self):
        self.loop.call_soon_threadsafe(self.loop.stop)