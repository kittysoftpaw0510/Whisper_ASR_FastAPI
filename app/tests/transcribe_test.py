import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import soundfile as sf

# 1. Load the locally downloaded model + processor
MODEL_PATH = "../../models/whisper-tiny"

processor = WhisperProcessor.from_pretrained(MODEL_PATH)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH)

# 2. Load audio file
# (must be 16kHz mono for Whisper, resample before if needed)
audio_input, samplerate = sf.read("./test.wav")
if samplerate != 16000:
    raise ValueError("Audio must be 16kHz for Whisper. Please resample.")

# 3. Preprocess audio
input_features = processor(audio_input, sampling_rate=16000, return_tensors="pt").input_features

# 4. Generate transcription (force English)
# Whisper needs decoder start tokens for language + task
forced_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")

with torch.no_grad():
    predicted_ids = model.generate(input_features, forced_decoder_ids=forced_ids)

# 5. Decode prediction
transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)

print("✅ Transcription:", transcription[0])
