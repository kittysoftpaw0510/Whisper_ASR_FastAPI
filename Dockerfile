FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y \
    git \
    curl \
    wget \
    build-essential \
    ffmpeg \
    libsndfile1 \
    python3.10 \
    python3.10-venv \
    python3.10-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m venv /opt/venv
RUN pip install --upgrade pip setuptools wheel

WORKDIR /app
COPY . /app

# Always install CPU deps
RUN pip install --no-cache-dir -r requirements.txt

# Install GPU-only deps if CUDA detected
RUN if [ "$(command -v nvidia-smi)" ]; then \
        pip install --no-cache-dir -r requirements-gpu.txt ; \
    fi

EXPOSE 3751

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "3751", "--reload"]
