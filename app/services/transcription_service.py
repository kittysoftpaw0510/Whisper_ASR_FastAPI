import os
import time
import torch
import soundfile as sf
import resampy
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from app.utils.model.model_download import ensure_download_models

TEMP_FILE_DIR = "temp_files"
os.makedirs(TEMP_FILE_DIR, exist_ok=True)

# Default device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Determine if vLLM is available (Linux GPU environment)
try:
    if DEVICE.startswith("cuda"):
        from vllm import InferenceEngine
        USE_VLLM = True
        print("vLLM is available: will use GPU inference")
    else:
        USE_VLLM = False
        print("CPU environment detected: using PyTorch Whisper")
except ImportError:
    USE_VLLM = False
    print("vLLM not installed or unavailable: using PyTorch Whisper")


class TranscriptionService:
    def __init__(self):
        self.models = {}
        self.MODEL_SIZES = ["tiny"]
        # self.MODEL_SIZES = ["tiny", "medium", "large-v2"]
        self.MODEL_PATHS = {name: f"models/whisper-{name}" for name in self.MODEL_SIZES}

        # Ensure models exist
        ensure_download_models(self.MODEL_SIZES)

        if USE_VLLM:
            self.load_vllm_engines()
        else:
            self.load_pytorch_models()

    def get_device_for_model(self, model_name):
        """
        Assign device per model:
        - Local CPU → cpu
        - Cloud GPU → medium=cuda:1, large=cuda:0, tiny=default DEVICE
        """
        if DEVICE == "cpu":
            return "cpu"
        if model_name == "medium":
            return "cuda:1"
        if model_name == "large-v2":
            return "cuda:0"
        return DEVICE

    # ---------- PyTorch Whisper ----------
    def load_pytorch_models(self):
        for name, path in self.MODEL_PATHS.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model {name} not found at {path}")
            print(f"Loading PyTorch Whisper model {name} on {self.get_device_for_model(name)}")
            processor = WhisperProcessor.from_pretrained(path)
            model = WhisperForConditionalGeneration.from_pretrained(path)
            model.to(self.get_device_for_model(name))
            model.eval()
            self.models[name] = {"processor": processor, "model": model}

    # ---------- vLLM Engines ----------
    def load_vllm_engines(self):
        for name, path in self.MODEL_PATHS.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model {name} not found at {path}")
            device = self.get_device_for_model(name)
            print(f"Loading vLLM engine {name} on {device}...")
            processor = WhisperProcessor.from_pretrained(path)
            engine = InferenceEngine(
                models=[path],
                device=device,
                tensor_parallel_size=1
            )
            self.models[name] = {"processor": processor, "engine": engine}

    # ---------- Transcription ----------
    async def transcribe(self, file, model_size="tiny"):
        response = {"success": False, "text": None, "error": None}
        temp_file = f"{TEMP_FILE_DIR}/temp_audio_{time.time()}.wav"

        try:
            # Save uploaded file
            audio_bytes = await file.read()
            with open(temp_file, "wb") as f:
                f.write(audio_bytes)

            # Preprocess audio
            audio_array, sr = sf.read(temp_file)
            if sr != 16000:
                audio_array = resampy.resample(audio_array, sr, 16000)
            if audio_array.ndim > 1:
                audio_array = audio_array.mean(axis=1)
            sf.write(temp_file, audio_array, 16000)

            # Reload processed audio
            audio_array, sr = sf.read(temp_file)
            model_entry = self.models[model_size]
            processor = model_entry["processor"]

            if USE_VLLM:
                # vLLM inference
                engine = model_entry["engine"]
                inputs = processor(audio_array, sampling_rate=sr, return_tensors="pt")["input_features"]
                if DEVICE != "cpu":
                    inputs = inputs.to(self.get_device_for_model(model_size))
                outputs = engine.generate(inputs)
                result = processor.batch_decode(outputs, skip_special_tokens=True)[0]
            else:
                # PyTorch Whisper inference
                model = model_entry["model"]
                device = self.get_device_for_model(model_size)
                inputs = processor(audio_array, sampling_rate=sr, return_tensors="pt")
                for k in inputs:
                    inputs[k] = inputs[k].to(device)
                with torch.no_grad():
                    predicted_ids = model.generate(inputs["input_features"])
                result = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

            response.update({"success": True, "text": result})

        except Exception as e:
            response["error"] = str(e)

        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

        return response
