import os
import requests
from app.utils.gcs import GCSHelper

from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = os.path.join(PERSISTENT_DIR, "models")

GCS_MODEL_DIR_URL = "upwork-temporary-access/dataset"

GCS_CREDENTIAL_PATH = "path/to/credential.json"

gcs = GCSHelper(GCS_CREDENTIAL_PATH)

def ensure_download_dataset(models=[]):
    os.makedirs(MODEL_DIR, exist_ok=True)
    for model_name in models:
        target_dir = os.path.join(MODEL_DIR, f"whisper-{model_name}")
        os.makedirs(target_dir, exist_ok=True)
        gcs.download_dir(GCS_MODEL_DIR_URL, target_dir)
        print(f"✅ {model_name} fully downloaded into {target_dir}")
