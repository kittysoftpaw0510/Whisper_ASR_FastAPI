import os
import requests
from app.utils.gcs import GCSHelper

from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = os.path.join(PERSISTENT_DIR, "models")

GCS_MODEL_DIR_URL = "upwork-temporary-access/models/whisper-{model}"

GCS_CREDENTIAL_PATH = "path/to/credential.json"

gcs = GCSHelper(GCS_CREDENTIAL_PATH)

def ensure_download_models(models=[]):
    os.makedirs(MODEL_DIR, exist_ok=True)
    for model_name in models:
        target_dir = os.path.join(MODEL_DIR, f"whisper-{model_name}")
        os.makedirs(target_dir, exist_ok=True)
        base_url = GCS_MODEL_DIR_URL.format(model=model_name)
        gcs.download_dir(base_url, target_dir)
        print(f"✅ {model_name} fully downloaded into {target_dir}")

def upload_models(models=[]):
    for model_name in models:
        base_url = os.path.join(MODEL_DIR, f"whisper-{model_name}")
        target_dir = GCS_MODEL_DIR_URL.format(model=model_name)
        gcs.upload_dir(base_url, target_dir)
        print(f"✅ {model_name} fully uploaded into {target_dir}")  