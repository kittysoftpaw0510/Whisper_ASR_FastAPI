# Base: NVIDIA CUDA runtime (supports GPU; CPU-only will also work)
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV PATH="/opt/venv/bin:$PATH"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    wget \
    build-essential \
    ffmpeg \
    libsndfile1 \
    python3 \
    python3-venv \
    python3-dev \
    netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python3 -m venv /opt/venv
RUN /opt/venv/bin/pip install --upgrade pip setuptools wheel

WORKDIR /app
COPY . /app

# Build argument to choose GPU deps
ARG USE_GPU=true

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && mv ~/.cargo/bin/uv /usr/local/bin/uv

# Install mandatory dependencies first
# RUN pip install --no-cache-dir -r requirements.txt
RUN uv pip install --system -r requirements.txt

# Install GPU-specific dependencies if requested
RUN if [ "$USE_GPU" = "true" ]; then \
uv pip install --system -r requirements-gpu.txt ; \
fi

EXPOSE 3751

# Production command: wait for MySQL and run Uvicorn with workers
# CMD sh -c "until nc -z mysql 3306; do echo 'Waiting for MySQL...'; sleep 2; done; \
#     uvicorn app.main:app --host 0.0.0.0 --port 3751 --workers 1"
