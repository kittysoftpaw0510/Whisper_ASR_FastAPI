# app/utils/dataset/dataset_download.py
# Download the dataset for evaluation(multilingual).

import os
import requests
from app.utils.gcs import GCSHelper

from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
DATASET_DIR = os.path.join(PERSISTENT_DIR, "dataset")

GCS_DATASET_DIR_URL = "gs://upwork-temporary-access/dataset"

# GCS_CREDENTIAL_PATH = "path/to/credential.json"
GCS_CREDENTIAL_PATH = os.getenv("GCS_CREDENTIAL_PATH", "credential.json")


gcs = GCSHelper(GCS_CREDENTIAL_PATH)

def dataset_exists():
    """Check if dataset already exists locally"""
    target_dir = os.path.join(DATASET_DIR, "dataset")
    if not os.path.exists(target_dir):
        return False
    
    # Check if directory has files (basic validation)
    files = os.listdir(target_dir)
    return len(files) > 0

def ensure_download_dataset():
    """Download dataset only if it doesn't exist locally"""
    if dataset_exists():
        print("✅ Dataset already exists, skipping download")
        return
        
    print("📥 Downloading dataset from GCS...")
    os.makedirs(DATASET_DIR, exist_ok=True)
    target_dir = os.path.join(DATASET_DIR, "dataset")
    os.makedirs(target_dir, exist_ok=True)
    
    try:
        gcs.download_dir(GCS_DATASET_DIR_URL, target_dir)
        print(f"✅ Dataset is fully downloaded into {target_dir}")
    except Exception as e:
        print(f"❌ Failed to download dataset: {e}")
        # Clean up partial download
        if os.path.exists(target_dir):
            import shutil
            shutil.rmtree(target_dir, ignore_errors=True)

def upload_dataset():
    """Upload local dataset to GCS"""
    local_dir = os.path.join(DATASET_DIR, "dataset")
    if not os.path.exists(local_dir):
        print(f"❌ Local dataset directory not found: {local_dir}")
        return
        
    try:
        gcs.upload_dir(local_dir, GCS_DATASET_DIR_URL)
        print(f"✅ Dataset uploaded to {GCS_DATASET_DIR_URL}")
    except Exception as e:
        print(f"❌ Failed to upload dataset: {e}")

if __name__ == "__main__":
    ensure_download_dataset()
