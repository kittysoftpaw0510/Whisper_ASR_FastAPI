import soundfile as sf
import resampy
import torch
import time
import os
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from app.utils.model.model_download import ensure_download_models

TEMP_FILE_DIR = "temp_files"
os.makedirs(TEMP_FILE_DIR, exist_ok=True)

class TranscriptionService:
    def __init__(self):
        self.models = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.MODEL_SIZES = ["tiny", "medium", "large-v2"]
        self.MODEL_PATHS = {name: f"models/whisper-{name}" for name in self.MODEL_SIZES}
        ensure_download_models(self.MODEL_SIZES)
        self.load_models()

    def load_models(self):
        for name, path in self.MODEL_PATHS.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model {name} not found at {path}")
            print(f"Loading {name} model...")
            processor = WhisperProcessor.from_pretrained(path)
            model = WhisperForConditionalGeneration.from_pretrained(path)
            model = model.to(self.device)
            model.eval()
            self.models[name] = (processor, model)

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
            sf.write(temp_file, audio_array, 16000)

            # Load audio for HF model
            audio_array, sr = sf.read(temp_file)
            processor, model = self.models[model_size]
            inputs = processor(audio_array, sampling_rate=sr, return_tensors="pt")

            # Move to GPU if available
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            # Attention mask
            attention_mask = torch.ones_like(inputs["input_features"])

            # Generation config
            generation_config = {
                "begin_suppress_tokens": [0, 1, 2],
                "attention_mask": attention_mask,
            }

            # Generate transcription
            with torch.no_grad():
                predicted_ids = model.generate(
                    inputs["input_features"],
                    **generation_config,
                )
            result = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

            response.update({"success": True, "text": result})

        except Exception as e:
            response["error"] = str(e)

        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

        return response
