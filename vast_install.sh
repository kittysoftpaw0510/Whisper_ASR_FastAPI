#!/bin/bash
set -e  # Exit on any error
set -u  # Treat unset variables as errors

echo "=== Updating package lists ==="
apt-get update

echo "=== Installing required packages ==="
apt-get install -y mysql-server

echo "=== Starting MySQL service ==="
service mysql start


echo "=== Configuring MySQL root user and database ==="
mysql -u root <<MYSQL_SCRIPT
ALTER USER 'root'@'localhost' IDENTIFIED WITH mysql_native_password BY 'password123';
FLUSH PRIVILEGES;
CREATE DATABASE IF NOT EXISTS speechmatic_api;
MYSQL_SCRIPT

echo "=== Cloning project repo ==="
# cd /workspace || mkdir -p /workspace && cd /workspace
# git clone -b main https://gitlab.com/speechmatic.ai/api.shobdo.ai.git
git clone https://gitlab.com/speechmatic.ai/api.shobdo.ai.git
cd api.shobdo.ai

echo "=== Installing Python dependencies ==="
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir -r requirements-gpu.txt

echo "=== Setting up environment file ==="
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "Please edit .env as needed"
fi

echo "=== Starting FastAPI app with Uvicorn ==="
uvicorn app.main:app --host 0.0.0.0 --port 3751 --workers 1
