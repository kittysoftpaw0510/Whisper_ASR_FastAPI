import argparse
import os

import requests
from app.utils.gcs import GCSHelper
from dotenv import load_dotenv

load_dotenv()

PERSISTENT_DIR = os.getenv("PERSISTENT_DIR", "tmp")
MODEL_DIR = os.path.join(PERSISTENT_DIR, "models")


def parse_args():
    parser = argparse.ArgumentParser(description="Download Whisper models from GCS")
    parser.add_argument(
        "--gcs-url",
        type=str,
        default=os.getenv(
            "GCS_MODEL_DIR_URL", "upwork-temporary-access/models/whisper-{model}"
        ),
        help="GCS URL pattern for model directory. Use {model} as placeholder.",
    )
    parser.add_argument(
        "--gcs-cred",
        type=str,
        default=os.getenv("GCS_CREDENTIAL_PATH", "credential/service-account.json"),
        help="Path to GCS credential JSON file",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["medium", "large-v2"],
        help="List of models to download (e.g., medium large-v2)",
    )
    return parser.parse_args()


args = parse_args()
gcs = GCSHelper(args.gcs_cred)


def model_exists(model_name):
    """Check if model already exists locally"""
    target_dir = os.path.join(MODEL_DIR, f"whisper-{model_name}")
    if not os.path.exists(target_dir):
        return False

    # Check if directory has files (basic validation)
    files = os.listdir(target_dir)
    return len(files) > 0


def ensure_download_models(models=[], gcs_url_pattern=None):
    """Download models only if they don't exist locally"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    for model_name in models:
        if model_exists(model_name):
            print(f"✅ {model_name} already exists, skipping download")
            continue

        print(f"📥 Downloading {model_name} from GCS...")
        target_dir = os.path.join(MODEL_DIR, f"whisper-{model_name}")
        os.makedirs(target_dir, exist_ok=True)
        base_url = gcs_url_pattern.format(model=model_name)

        try:
            gcs.download_dir(base_url, target_dir)
            print(f"✅ {model_name} fully downloaded into {target_dir}")
        except Exception as e:
            print(f"❌ Failed to download {model_name}: {e}")
            # Clean up partial download
            if os.path.exists(target_dir):
                import shutil

                shutil.rmtree(target_dir, ignore_errors=True)


def upload_models(models=[], gcs_url_pattern=None):
    for model_name in models:
        base_url = os.path.join(MODEL_DIR, f"whisper-{model_name}")
        target_dir = gcs_url_pattern.format(model=model_name)
        gcs.upload_dir(base_url, target_dir)
        print(f"✅ {model_name} fully uploaded into {target_dir}")


if __name__ == "__main__":
    args = parse_args()
    ensure_download_models(args.models, args.gcs_url)
