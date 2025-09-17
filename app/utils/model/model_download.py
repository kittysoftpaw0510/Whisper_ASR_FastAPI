import os
import requests
from app.utils.gcs import GCSHelper

from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = os.path.join(PERSISTENT_DIR, "models")

GCS_MODEL_DIR_URL = "gs://upwork-temporary-access/models/whisper-{model}"

GCS_CREDENTIAL_PATH = os.getenv("GCS_CREDENTIAL_PATH", "credential.json")

gcs = GCSHelper(GCS_CREDENTIAL_PATH)

def model_exists(model_name):
    """Check if model already exists locally"""
    target_dir = os.path.join(MODEL_DIR, f"whisper-{model_name}")
    if not os.path.exists(target_dir):
        return False
    
    # Check if directory has files (basic validation)
    files = os.listdir(target_dir)
    return len(files) > 0

def ensure_download_models(models=[]):
    """Download models only if they don't exist locally"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    for model_name in models:
        if model_exists(model_name):
            print(f"✅ {model_name} already exists, skipping download")
            continue
            
        print(f"📥 Downloading {model_name} from GCS...")
        target_dir = os.path.join(MODEL_DIR, f"whisper-{model_name}")
        os.makedirs(target_dir, exist_ok=True)
        base_url = GCS_MODEL_DIR_URL.format(model=model_name)
        
        try:
            gcs.download_dir(base_url, target_dir)
            print(f"✅ {model_name} fully downloaded into {target_dir}")
        except Exception as e:
            print(f"❌ Failed to download {model_name}: {e}")
            # Clean up partial download
            if os.path.exists(target_dir):
                import shutil
                shutil.rmtree(target_dir, ignore_errors=True)

def upload_models(models=[]):
    for model_name in models:
        base_url = os.path.join(MODEL_DIR, f"whisper-{model_name}")
        target_dir = GCS_MODEL_DIR_URL.format(model=model_name)
        gcs.upload_dir(base_url, target_dir)
        print(f"✅ {model_name} fully uploaded into {target_dir}")  

if __name__ == "__main__":
    ensure_download_models(["medium", "large-v2"])
