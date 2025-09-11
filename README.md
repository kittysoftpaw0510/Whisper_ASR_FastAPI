# api.shobdo.ai

This is FastAPI server for Whisper model with vLLM.

## Requirements

- Python 3.10+
- FastAPI
- Uvicorn
- NVDIA GPU (2x GPU 24GB+) (For deployment)
- CUDA 12.x

## Project Structure
.
├── src
│   └── api_shobdo_ai
│   ├── __init__.py
│   ├── database
│   │   ├── models
│   │   │   └── models.py
│   │   └── schemas
│   │       └── schemas.py
│   ├── main.py
│   ├── evaluate.py
│   ├── routers
│   │   ├── auth.py
│   │   └── transcribe.py
│   ├── services
│   │   ├── authentication.py
│   │   └── transcription_service.py
│   └── utils
│       ├── database
│       │   ├── database_base.py
│       │   └── database_init.py
│       └── model
│           └── model_download.py
│   └── training
│       └── retrain.py
│       └── evaluation.py
├── Dockerfile
├── docker-compose.yml
├── README.md
├── requirements-test.txt
├── requirements-gpu.txt
├── requirements.txt
├── .env.example
└── test
    └── test_client.py

## 👩‍⚕️Development

1. Install MySQL Server
Maybe you can install xampp or other mysql server for local development

2. Clone the repository
```bash
git clone https://gitlab.com/shobdo.ai/api.shobdo.ai.git
```

3. Install dependencies

First, install `uv` for faster Python package installation:
```bash
pip install uv
```

Then install the package:
```bash
# For development installation with all tools
make install

# For GPU support (deployment)
make install-gpu
```

Development Commands:
```bash
# Format code
make format

# Run linting
make lint

# Run tests
make test

# Run all checks (format, lint, test)
make all

# Clean up build artifacts
make clean
```

Optional: Set up pre-commit hooks for automatic formatting on commit:
```bash
pre-commit install
```

3. Run the server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 3751 --reload
```

## 🚀Deployment
### 🚀Deployment with Vast.ai instance

- You can use vast_install.sh for one-click deployment.

1. Install MySQL Server
```bash
apt update
apt install -y mysql-server
# Start MySQL in the background
# mysqld_safe &
sudo service mysql start

# config
mysql -u root <<MYSQL_SCRIPT
ALTER USER 'root'@'localhost' IDENTIFIED WITH mysql_native_password BY 'password123';
FLUSH PRIVILEGES;
CREATE DATABASE IF NOT EXISTS speechmatic_api;
MYSQL_SCRIPT
```

2. Clone the repository
```bash
git clone https://gitlab.com/shobdo.ai/api.shobdo.ai.git
cd api.shobdo.ai
```

3. Download Whisper models

There are two ways to download the models:

#### Option 1: Download from GCS (Google Cloud Storage)
```bash
# Download models using default settings
python -m app.utils.model.model_download

# Or specify custom GCS settings
python -m app.utils.model.model_download \
  --gcs-url "your-bucket/models/whisper-{model}" \
  --gcs-cred "path/to/your/credentials.json" \
  --models medium large-v2

# Environment variables can also be used:
export GCS_MODEL_DIR_URL="your-bucket/models/whisper-{model}"
export GCS_CREDENTIAL_PATH="path/to/your/credentials.json"
python -m app.utils.model.model_download
```

#### Option 2: Download directly from Hugging Face (No credentials needed)
```bash
# Download models from Hugging Face
python -m app.utils.model.model_download_huggingface

# This will download:
# - whisper-medium
# - whisper-large-v2
# into the tmp/models directory

# The script will automatically:
# - Create necessary directories
# - Skip already downloaded files
# - Download all required model files (weights, config, tokenizer, etc.)
```

Both methods will place the models in the correct location for vLLM to use them. Choose the method that works best for your setup:
- Use GCS method if you have custom-trained models or organization-specific versions
- Use Hugging Face method if you want the original OpenAI Whisper models or don't have GCS credentials

4. Install dependencies
```bash
pip install -r requirements.txt
pip install -r requirements-gpu.txt
```

5. Configure .env
Set secret key for JWT and mysql url with username and password.
```bash
mv .env.example .env
nano .env
```

6. Open Port
```bash
sudo ufw allow 3751
sudo ufw status
```

6. Run the server
```bash
nohup env CUDA_VISIBLE_DEVICES=0 vllm serve tmp/models/whisper-medium --port 8001 --tensor-parallel-size 1 > vllm_medium.log 2>&1 &
nohup env CUDA_VISIBLE_DEVICES=1 vllm serve tmp/models/whisper-large-v2 --port 8002 --tensor-parallel-size 1 > vllm_large_v2.log 2>&1 &


uvicorn app.main:app --host 0.0.0.0 --port 3751 --workers 1
# nohup uvicorn app.main:app --host 0.0.0.0 --port 3751 --workers 1 > uvicorn.log 2>&1 &
```

7. Evaluate
```bash
nohup python -m app.evaluate >> evaluate.log 2>&1 &
tail -f evaluate.log
```

### 🚀Deployment with Docker
1. Clone the repository
```bash
git clone https://gitlab.com/shobdo.ai/api.shobdo.ai.git
cd api.shobdo.ai
```

2. Build the Docker image
```bash
docker compose build
```

3. Run the Docker container
```bash
docker compose up -d
```

4. Stop Docker container
```bash
docker compose down
```

## 👌Test
### Curl Script
```bash
curl -X POST http://<Target URL>:<Port>/auth/token -H "Content-Type: application/json" -d '{"username": "testuser", "password": "testpassword"}'
curl -X GET http://<Target URL>:<Port>/whisper/status -H "Authorization: Bearer <token>"
```

### Python Script
1. Install requirements
```bash
pip install -r requirements-test.txt
```

2. Prepare test audio file(.wav)
- Copy audio file to `test/audio/`
- Edit test_client.py
    AUDIO_FILES and Base URL

3. Run tests
```bash
cd test
python test_client.py
```
