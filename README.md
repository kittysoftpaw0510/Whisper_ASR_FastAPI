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
├── app
│   ├── __init__.py
│   ├── database
│   │   ├── models
│   │   │   └── models.py
│   │   └── schemas
│   │       └── schemas.py
│   ├── main.py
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
git clone https://gitlab.com/speechmatic.ai/api.shobdo.ai.git
```

3. Install dependencies
```bash
pip install -r requirements.txt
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
git clone https://gitlab.com/speechmatic.ai/api.shobdo.ai.git
cd api.shobdo.ai
```

3. Install dependencies
```bash
pip install -r requirements.txt
pip install -r requirements-gpu.txt
```

4. Configure .env
Set secret key for JWT and mysql url with username and password.
```bash
mv .env.example .env
nano .env
```

5. Run the server
```bash
CUDA_VISIBLE_DEVICES=0 vllm serve tmp/models/whisper-medium \
  --port 8001
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 1 \
  --pt-load-map-location '{"": "cuda:0"}'



CUDA_VISIBLE_DEVICES=1 vllm serve tmp/models/whisper-large-v2 \
  --port 8002
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 1 \
  --pt-load-map-location '{"": "cuda:1"}'


uvicorn app.main:app --host 0.0.0.0 --port 3751 --workers 1
```

### 🚀Deployment with Docker
1. Clone the repository
```bash
git clone https://gitlab.com/speechmatic.ai/api.shobdo.ai.git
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