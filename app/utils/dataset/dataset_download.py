import os
import requests

from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
DATASET_DIR = os.path.join(PERSISTENT_DIR, "dataset")

DATASET_TRAINING_DIR = os.path.join(DATASET_DIR, "training")
DATASET_EVALUATION_DIR = os.path.join(DATASET_DIR, "evaluation")

BASE_URL_TEMPLATE = "https://huggingface.co/openai/whisper-{model}/resolve/main"

def download_file(url, save_path):
    # if os.path.exists(save_path):
    #     print(f"✔ Already exists: {save_path}")
    #     return
    # print(f"⬇ Downloading {url} → {save_path}")
    # try:
    #     response = requests.get(url, stream=True)
    #     response.raise_for_status()
    #     with open(save_path, "wb") as f:
    #         for chunk in response.iter_content(chunk_size=8192):
    #             f.write(chunk)
    #     print(f"✔ Saved: {save_path}")
    # except Exception as e:
    #     print(f"❌ Failed to download {url}: {e}")
    pass

def ensure_download_dataset(dataset_type="train"):
    # os.makedirs(MODEL_DIR, exist_ok=True)
    # for model_name in models:
    #     target_dir = os.path.join(MODEL_DIR, f"whisper-{model_name}")
    #     os.makedirs(target_dir, exist_ok=True)
    #     base_url = BASE_URL_TEMPLATE.format(model=model_name)
    #     for fname in FILES:
    #         url = f"{base_url}/{fname}"
    #         save_path = os.path.join(target_dir, fname)
    #         download_file(url, save_path)
    #     print(f"✅ {model_name} fully downloaded into {target_dir}")
    pass

if __name__ == "__main__":
    ensure_download_dataset(dataset_type="evaluation")
