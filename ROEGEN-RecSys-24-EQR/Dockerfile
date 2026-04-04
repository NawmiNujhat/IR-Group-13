FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# Install runtime utilities; build-essential helps if a wheel fallback is needed.
RUN apt-get update \
    ; apt-get install -y --no-install-recommends build-essential git curl \
    ; rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching.
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /tmp/requirements.txt

# Source code and data are mounted at runtime via docker-compose volume.
CMD ["bash"]
