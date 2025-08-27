import os
import time
import torch
import soundfile as sf
import resampy
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from app.utils.model.model_download import ensure_download_models

MODEL_DIR = os.getenv("MODEL_BASE", "models")
TEMP_FILE_DIR = "temp_files"
os.makedirs(TEMP_FILE_DIR, exist_ok=True)

# Default device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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
    def __init__(self):
        self.models = {}
        # self.MODEL_SIZES = ["tiny"]
        self.MODEL_SIZES = ["medium", "large-v2"]
        self.MODEL_PATHS = {name: os.path.join(MODEL_DIR, f"whisper-{name}") for name in self.MODEL_SIZES}

        # Ensure models exist
        ensure_download_models(self.MODEL_SIZES)

        if USE_VLLM:
            self.load_vllm_models()
        else:
            self.load_pytorch_models()

    # ---------- PyTorch Whisper ----------
    def load_pytorch_models(self):
        for name in self.MODEL_SIZES:
            path = os.path.join(MODEL_DIR, f"whisper-{name}")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model {name} not found at {path}")
            print(f"Loading PyTorch Whisper model {name} on {DEVICE}")
            processor = WhisperProcessor.from_pretrained(path)
            model = WhisperForConditionalGeneration.from_pretrained(path)
            model.to(DEVICE).eval()
            self.models[name] = {"processor": processor, "model": model}

    # ---------- vLLM Whisper ----------
    def load_vllm_models(self):
        for name in self.MODEL_SIZES:
            # Use locally downloaded model path instead of HF Hub
            local_model_path = os.path.join(MODEL_DIR, f"whisper-{name}")

            if not os.path.exists(local_model_path):
                raise FileNotFoundError(f"Local Whisper model not found: {local_model_path}")

            print(f"Loading Whisper {name} from {local_model_path} with vLLM...")
            llm = LLM(
                model=local_model_path,
                max_model_len=448,
                limit_mm_per_prompt={"audio": 1},
                kv_cache_dtype="fp8",
            )
            self.models[name] = {"llm": llm}

    # ---------- Transcription ----------
    async def transcribe(self, file, model_size="medium"):
        response = {"success": False, "text": None, "error": None}
        temp_file = f"{TEMP_FILE_DIR}/temp_audio_{time.time()}.wav"

        try:
            # Save file
            audio_bytes = await file.read()
            with open(temp_file, "wb") as f:
                f.write(audio_bytes)

            # Preprocess → 16kHz mono
            audio_array, sr = sf.read(temp_file)
            if sr != 16000:
                audio_array = resampy.resample(audio_array, sr, 16000)
            if audio_array.ndim > 1:
                audio_array = audio_array.mean(axis=1)
            sf.write(temp_file, audio_array, 16000)

            if USE_VLLM:
                llm = self.models[model_size]["llm"]

                # Prepare vLLM prompt with audio
                prompts = [{
                    "prompt": "<|startoftranscript|>",
                    "multi_modal_data": {
                        "audio": AudioAsset(temp_file).audio_and_sample_rate,
                    },
                }]

                sampling_params = SamplingParams(
                    temperature=0,
                    top_p=1.0,
                    max_tokens=200,
                )

                outputs = llm.generate(prompts, sampling_params)
                result = outputs[0].outputs[0].text

            else:
                model_entry = self.models[model_size]
                processor = model_entry["processor"]
                model = model_entry["model"]

                inputs = processor(audio_array, sampling_rate=16000, return_tensors="pt")
                inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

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