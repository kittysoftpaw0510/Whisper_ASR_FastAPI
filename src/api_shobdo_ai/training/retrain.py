import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import evaluate
import numpy as np
import torch
from datasets import Audio, Dataset, DatasetDict
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

# ---------------- Config ----------------
PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
AUDIO_DIR = os.path.join(PERSISTENT_DIR, "dataset/training/audio")
JSON_DIR = os.path.join(PERSISTENT_DIR, "dataset/training/transcription")
OUTPUT_DIR = os.path.join(PERSISTENT_DIR, "models", "whisper-finetuned-multilang")

MODEL_NAME = "openai/whisper-small"  # change to medium, large-v2, etc.
TASK = "transcribe"


# ---------------- Helpers ----------------
def clean_text(text):
    text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"<.*?>", "", text)
    return " ".join(text.split())


def load_reference(json_path):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None, None, None
    segments = [
        seg
        for seg in data.get("AudioChunk", {}).get("Segments", [])
        if seg.get("Text", "").strip()
    ]
    if not segments:
        return None, None, None
    text = clean_text(" ".join(seg["Text"] for seg in segments).strip())

    lang = None
    if "PrimaryLanguage" in segments[0]:
        raw = segments[0]["PrimaryLanguage"][0]
        lang = raw.split("-")[0]
    return text, segments, lang


# ---------------- Build dataset list ----------------
samples = []
for lang_dir in os.listdir(JSON_DIR):
    trans_path = os.path.join(JSON_DIR, lang_dir)
    audio_path = os.path.join(AUDIO_DIR, lang_dir)
    if not os.path.isdir(trans_path) or not os.path.isdir(audio_path):
        continue

    for jf in os.listdir(trans_path):
        if not jf.endswith(".json"):
            continue
        base = os.path.splitext(jf)[0]
        af_candidates = [
            os.path.join(audio_path, f)
            for f in os.listdir(audio_path)
            if os.path.splitext(f)[0] == base
        ]
        if not af_candidates:
            continue

        ref_text, segments, lang = load_reference(os.path.join(trans_path, jf))
        if not ref_text:
            continue

        # fallback: use folder name as language
        if not lang:
            lang = lang_dir

        samples.append(
            {"audio": af_candidates[0], "sentence": ref_text, "language": lang}
        )

print(
    f"Loaded {len(samples)} samples across {len(set(s['language'] for s in samples))} languages"
)

# ---------------- Hugging Face dataset ----------------
dataset = Dataset.from_list(samples)
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

# Split train/test
dataset = dataset.train_test_split(test_size=0.1, seed=42)
dataset = DatasetDict({"train": dataset["train"], "test": dataset["test"]})

# ---------------- Preprocessing ----------------
feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME, task=TASK)
processor = WhisperProcessor.from_pretrained(MODEL_NAME, task=TASK)


def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    # language-specific tokenization
    tok = WhisperTokenizer.from_pretrained(
        MODEL_NAME, language=batch["language"], task=TASK
    )
    batch["labels"] = tok(batch["sentence"]).input_ids
    return batch


dataset = dataset.map(prepare_dataset, remove_columns=dataset["train"].column_names)


# ---------------- Data Collator ----------------
@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], np.ndarray]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch


data_collator = DataCollatorSpeechSeq2Seq(processor)

# ---------------- Model + LoRA ----------------
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)
model = get_peft_model(model, lora_config)

# ---------------- Metrics ----------------
wer_metric = evaluate.load("wer")


def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_ids[label_ids == -100] = tokenizer.pad_token_id
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


# ---------------- Hourly Checkpoint Callback ----------------
class HourlyCheckpointCallback(TrainerCallback):
    def __init__(self, save_dir, interval_seconds=3600, keep_last=2):
        self.save_dir = save_dir
        self.interval = interval_seconds
        self.keep_last = keep_last
        self.last_save_time = None
        self.saved = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.last_save_time = time.time()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        now = time.time()
        if now - self.last_save_time >= self.interval:
            checkpoint_dir = f"{self.save_dir}/hourly-{int(state.global_step)}"
            kwargs["model"].save_pretrained(checkpoint_dir)
            kwargs["tokenizer"].save_pretrained(checkpoint_dir)
            print(
                f"\n[HourlyCheckpoint] Saved fallback checkpoint at step {state.global_step} → {checkpoint_dir}"
            )
            self.last_save_time = now

            # manage old checkpoints
            self.saved.append(checkpoint_dir)
            if len(self.saved) > self.keep_last:
                old = self.saved.pop(0)
                if os.path.exists(old):
                    shutil.rmtree(old, ignore_errors=True)
                    print(f"[HourlyCheckpoint] Removed old checkpoint {old}")
        return control


# ---------------- Training ----------------
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    warmup_steps=200,
    num_train_epochs=5,
    save_steps=500,
    eval_steps=500,
    logging_steps=100,
    evaluation_strategy="steps",
    save_total_limit=2,
    predict_with_generate=True,
    generation_max_length=225,
    fp16=torch.cuda.is_available(),
    push_to_hub=False,
)

hourly_callback = HourlyCheckpointCallback(
    save_dir=OUTPUT_DIR, interval_seconds=3600, keep_last=2
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
    callbacks=[hourly_callback],
)

trainer.train()

# ---------------- Save final ----------------
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"Multilingual fine-tuned model saved at {OUTPUT_DIR}")
