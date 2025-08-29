import asyncio
import os
import time
import torch
import soundfile as sf
import resampy
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from app.utils.model.model_download import ensure_download_models

from collections import deque

from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = os.path.join(PERSISTENT_DIR, "models")

TEMP_FILE_DIR = "temp_files"
os.makedirs(TEMP_FILE_DIR, exist_ok=True)

# Default device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_GPUS = torch.cuda.device_count()
print("Available GPUs:", NUM_GPUS)

torch.cuda.empty_cache()

# Determine if vLLM is available (Linux GPU environment)
if DEVICE.startswith("cuda"):
    # Check vLLM availability
    try:
        from vllm import LLM, SamplingParams
        from vllm.assets.audio import AudioAsset
        USE_VLLM = True
        print("✅ vLLM available: using Whisper with vLLM backend")
    except ImportError:
        USE_VLLM = False
        print("⚠️ vLLM not installed: falling back to PyTorch Whisper")
else:
    USE_VLLM = False
    print("CPU environment detected: using PyTorch Whisper")



class TranscriptionService:
    def __init__(self, batch_size=4, batch_interval=0.2):
        self.models = {}
        # self.MODEL_SIZES = ["tiny"]
        self.MODEL_SIZES = ["medium", "large-v2"]
        self.MODEL_PATHS = {name: os.path.join(MODEL_DIR, f"whisper-{name}") for name in self.MODEL_SIZES}
        ensure_download_models(self.MODEL_SIZES)

        if USE_VLLM:
            self.load_vllm_models()
        else:
            self.load_pytorch_models()

        # ----- batching -----
        self.batch_queue = deque()
        self.batch_size = batch_size
        self.batch_interval = batch_interval
        self.loop = asyncio.get_event_loop()
        self.loop.create_task(self._batch_worker())

    # ---------- PyTorch Whisper ----------
    def load_pytorch_models(self):
        gpu_devices = [f"cuda:{i}" for i in range(NUM_GPUS)] if NUM_GPUS > 0 else [DEVICE]
        for i, name in enumerate(self.MODEL_SIZES):
            path = self.MODEL_PATHS[name]
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model {name} not found at {path}")
            processor = WhisperProcessor.from_pretrained(path)
            device = gpu_devices[i % len(gpu_devices)] if NUM_GPUS > 0 else DEVICE
            model = WhisperForConditionalGeneration.from_pretrained(path).to(device).eval()
            self.models[name] = {"processor": processor, "model": model, "device": device}
            print(f"✅ Loaded {name} on {device}")

    # ---------- vLLM Whisper ----------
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
                # kv_cache_dtype="fp16",
                tensor_parallel_size=1,
                gpu_memory_utilization=0.9,
                device=device
            )
            self.models[name] = {"llm": llm}
            print(f"✅ Loaded {name} with vLLM on {NUM_GPUS} GPUs")

    # ---------- submit audio for transcription ----------
    async def transcribe(self, file, model_size="medium"):
        temp_file = f"{TEMP_FILE_DIR}/temp_audio_{time.time()}.wav"

        audio_bytes = await file.read()
        with open(temp_file, "wb") as f:
            f.write(audio_bytes)

        audio_array, sr = sf.read(temp_file)
        if sr != 16000:
            audio_array = resampy.resample(audio_array, sr, 16000)
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)
        sf.write(temp_file, audio_array, 16000)

        future = self.loop.create_future()
        self.batch_queue.append((temp_file, model_size, future))
        return await future

    # ---------- batch worker ----------
    async def _batch_worker(self):
        while True:
            if not self.batch_queue:
                await asyncio.sleep(self.batch_interval)
                continue

            batch = []
            futures = []
            while self.batch_queue and len(batch) < self.batch_size:
                audio_path, model_size, fut = self.batch_queue.popleft()
                batch.append((audio_path, model_size))
                futures.append(fut)

            print(f"[BATCH] Processing {len(batch)} audio files at {time.strftime('%X')}")
            results = await self._process_batch(batch)

            for fut, res in zip(futures, results):
                if not fut.done():
                    fut.set_result(res)

    # ---------- batch processing ----------
        # ---------- batch processing ----------
    async def _process_batch(self, batch):
        responses = []

        if USE_VLLM:
            # group by model
            model_batches = {}
            for audio_path, model_size in batch:
                model_batches.setdefault(model_size, []).append(audio_path)

            for model_size, audio_paths in model_batches.items():
                llm = self.models[model_size]["llm"]
                prompts = []
                for path in audio_paths:
                    try:
                        # Load audio locally (instead of using AudioAsset)
                        audio_array, sr = sf.read(path)
                        if sr != 16000:
                            audio_array = resampy.resample(audio_array, sr, 16000)
                        if audio_array.ndim > 1:
                            audio_array = audio_array.mean(axis=1)

                        prompts.append({
                            "prompt": "<|startoftranscript|>",
                            "multi_modal_data": {"audio": (audio_array, 16000)},
                        })
                    except Exception as e:
                        responses.append({"success": False, "text": None, "error": str(e)})

                if not prompts:
                    continue

                sampling_params = SamplingParams(
                    temperature=0,
                    top_p=1.0,
                    max_tokens=200
                )
                try:
                    outputs = llm.generate(prompts, sampling_params)
                    for out in outputs:
                        text = out.outputs[0].text
                        responses.append({"success": True, "text": text, "error": None})
                except Exception as e:
                    for _ in prompts:
                        responses.append({"success": False, "text": None, "error": str(e)})
                finally:
                    for path in audio_paths:
                        if os.path.exists(path):
                            os.remove(path)

        else:
            # PyTorch CPU/GPU fallback
            for audio_path, model_size in batch:
                model_entry = self.models[model_size]
                processor = model_entry["processor"]
                model = model_entry["model"]
                device = model_entry["device"]

                try:
                    audio_array, sr = sf.read(audio_path)
                    if sr != 16000:
                        audio_array = resampy.resample(audio_array, sr, 16000)
                    if audio_array.ndim > 1:
                        audio_array = audio_array.mean(axis=1)

                    inputs = processor(audio_array, sampling_rate=16000, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    with torch.no_grad():
                        predicted_ids = model.generate(inputs["input_features"])
                    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

                    responses.append({"success": True, "text": text, "error": None})
                except Exception as e:
                    responses.append({"success": False, "text": None, "error": str(e)})
                finally:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)

        return responses
