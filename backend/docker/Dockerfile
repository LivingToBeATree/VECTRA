# syntax=docker/dockerfile:1

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/backend/.cache/huggingface \
    SUPERTONIC_CACHE_DIR=/app/backend/.cache/supertonic

WORKDIR /app/backend

# System deps used by audio/ML packages (soundfile/onnxruntime).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Runtime directories expected by the app.
RUN mkdir -p /app/backend/data/chroma /app/backend/.cache

EXPOSE 8000

# Bind to 0.0.0.0 inside the container.
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
