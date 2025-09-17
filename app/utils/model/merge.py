import os
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel

def merge_models(base_id, adapter_path, out_dir):
    processor = WhisperProcessor.from_pretrained(base_id)
    base = WhisperForConditionalGeneration.from_pretrained(base_id, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, adapter_path)
    merged = model.merge_and_unload()  # folds LoRA into base weights

    processor.save_pretrained(out_dir)
    merged.save_pretrained(out_dir, safe_serialization=True)
    print("Saved to", out_dir)

if __name__ == "__main__":
    BASE_ID = "tmp/models/whisper-medium"
    ADAPTER_PATH = "tmp/models/whisper-medium-finetuned"
    OUT_DIR = "tmp/models/whisper-medium-finetuned-merged"
    merge_models(BASE_ID, ADAPTER_PATH, OUT_DIR)
