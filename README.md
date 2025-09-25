# 🎤 Shobdo.ai - Audio Transcription API

Advanced AI-powered audio transcription service using Whisper models with vLLM optimization. Convert your audio files to text with high accuracy and speed.

## 📚 Documentation

- **[📖 User Guide](docs/USER_GUIDE.md)** - Easy-to-follow guide for non-technical users
- **[🔧 API Documentation](docs/API_DOCUMENTATION.md)** - Complete API reference with examples
- **[🚀 Deployment Guide](docs/DEPLOYMENT_GUIDE.md)** - Server setup and deployment instructions
- **[⚡ Quick Reference](docs/QUICK_REFERENCE.md)** - Essential commands and endpoints

## ✨ Features

- **Multiple Whisper Models**: tiny, small, medium, large, large-v2
- **50+ Languages**: English, Spanish, French, German, Hindi, Bengali, and more
- **Credit-Based Billing**: Pay only for what you use
- **Stripe Integration**: Secure payment processing
- **Rate Limiting**: Built-in protection and fair usage
- **High Performance**: vLLM optimization for GPU acceleration
- **RESTful API**: Easy integration with any application

## 🚀 Quick Start

### For Users (API Consumers)
1. **Read the [User Guide](docs/USER_GUIDE.md)** - Everything you need to know
2. **Check [API Documentation](docs/API_DOCUMENTATION.md)** - Technical details
3. **Use [Quick Reference](docs/QUICK_REFERENCE.md)** - Essential commands

### For Developers (API Deployment)
1. **Follow [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)** - Complete setup instructions
2. **Use Docker** for easiest deployment
3. **Configure environment** variables properly

## 💻 System Requirements

- Python 3.10+
- FastAPI & Uvicorn
- NVIDIA GPU (2x GPU 24GB+) for production
- CUDA 12.x
- MySQL 8.0+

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

## 🛠️ Development Setup

**For detailed instructions, see [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)**

### Quick Development Setup:

1. **Install MySQL Server**
   ```bash
   # Ubuntu/Debian
   sudo apt install mysql-server

   # macOS
   brew install mysql
   ```

2. **Clone Repository**
   ```bash
   git clone https://gitlab.com/shobdo.ai/api.shobdo.ai.git
   cd api.shobdo.ai
   ```

3. **Setup Environment**
   ```bash
   # Create virtual environment
   python3.10 -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # .venv\Scripts\activate   # Windows

   # Install dependencies
   pip install -r requirements.txt
   ```

4. **Configure Database**
   ```bash
   # Copy environment template
   cp .env.example .env
   # Edit .env with your database settings
   ```

5. **Run Development Server**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 3751 --reload
   ```

## 🚀 Production Deployment

**⚠️ For complete deployment instructions, see [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)**

### 🐳 Docker Deployment (Recommended)

```bash
# Clone and configure
git clone https://gitlab.com/shobdo.ai/api.shobdo.ai.git
cd api.shobdo.ai
cp .env.example .env
# Edit .env with your settings

# Deploy with Docker
docker compose up -d
```

### 🖥️ Manual Deployment with Vast.ai

You can use `vast_install.sh` for one-click deployment on Vast.ai instances.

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
```bash
python -m app.utils.model.model_download
```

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

# nohup env CUDA_VISIBLE_DEVICES=0 vllm serve tmp/models/whisper-medium-finetuned --port 8003 --tensor-parallel-size 1 > vllm_medium.log 2>&1 &
# nohup env CUDA_VISIBLE_DEVICES=1 vllm serve tmp/models/whisper-large-v2-finetuned --port 8004 --tensor-parallel-size 1 > vllm_large_v2.log 2>&1 &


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

## 🧪 Testing

### Quick API Test
```bash
# Get access token
curl -X POST "http://localhost:3751/auth/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=testuser&password=testpassword"

# Check API status
curl -X GET "http://localhost:3751/whisper/status" \
  -H "Authorization: Bearer <your_token>"

# Test transcription
curl -X POST "http://localhost:3751/whisper/transcribe" \
  -H "Authorization: Bearer <your_token>" \
  -F "file=@test_audio.wav" \
  -F "model_size=tiny"
```

### Automated Testing
```bash
# Install test dependencies
pip install -r requirements-test.txt

# Prepare test files
# Copy audio files to test/audio/
# Edit test_client.py with your settings

# Run tests
cd test
python test_client.py
```

## 📊 API Usage Examples

See [API Documentation](docs/API_DOCUMENTATION.md) for complete examples including:
- Authentication flows
- File upload and transcription
- Billing and credit management
- Error handling
- Rate limiting

## 🔧 Configuration

Key environment variables (see `.env.example`):
```bash
SECRET_KEY=your_secret_key
SQLALCHEMY_DATABASE_URL_LOCAL=mysql+pymysql://user:pass@localhost/db
STRIPE_SECRET_KEY=sk_test_your_stripe_key
RATE_LIMIT=100/minute
MAX_REQUEST_SIZE=104857600  # 100MB
```

## 🎯 Pricing

| Model | Accuracy | Speed | Cost per minute |
|-------|----------|-------|----------------|
| tiny | Basic | Fastest | $0.001 |
| small | Good | Fast | $0.002 |
| medium | Better | Moderate | $0.005 |
| large | High | Slow | $0.01 |
| large-v2 | Highest | Slowest | $0.012 |

## 📞 Support

- **Documentation**: Check the `docs/` folder
- **Issues**: Create GitHub/GitLab issues
- **Email**: faria.azim@speechmatic.ai
- **API Status**: `GET /whisper/status`

## 📄 License

This project is proprietary software. See license terms for usage rights.

---

**🚀 Ready to transcribe? Check out our [User Guide](docs/USER_GUIDE.md) to get started!**
