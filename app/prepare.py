
#!/usr/bin/env python3
"""
Preparation script to download models, datasets, and initialize database.
Run this before starting the application.
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add app to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

from app.utils.model.model_download_huggingface import ensure_download_models as download_hf_models
from app.utils.model.model_download import ensure_download_models as download_gcs_models
from app.utils.dataset.dataset_download import ensure_download_dataset
from app.utils.database.database_init import init_db

# Configuration
DEFAULT_MODELS = ["medium", "large-v2"]
USE_HUGGINGFACE = os.getenv("USE_HUGGINGFACE", "false").lower() == "true"

def download_models(models=None):
    """Download Whisper models from either Hugging Face or GCS"""
    if models is None:
        models = DEFAULT_MODELS
    
    print(f"📥 Downloading models: {models}")
    
    if USE_HUGGINGFACE:
        print("Using Hugging Face as model source...")
        download_hf_models(models)
    else:
        print("Using GCS as model source...")
        download_gcs_models(models)
    
    print("✅ Models download completed")

def download_datasets(models=None):
    """Download datasets from GCS"""
    if models is None:
        models = DEFAULT_MODELS
    
    print(f"📥 Downloading datasets for models: {models}")
    ensure_download_dataset(models)
    print("✅ Dataset download completed")

def prepare_database():
    """Initialize database tables and default user"""
    print("🗄️ Initializing database...")
    init_db()
    print("✅ Database initialization completed")

def main():
    """Main preparation function"""
    print("🚀 Starting preparation process...")
    
    try:
        # 1. Download models
        download_models()
        
        # 2. Download datasets
        download_datasets()
        
        # 3. Prepare database
        prepare_database()
        
        print("\n🎉 All preparation steps completed successfully!")
        print("You can now start the application with:")
        print("uvicorn app.main:app --host 0.0.0.0 --port 3751")
        
    except Exception as e:
        print(f"❌ Preparation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

