# Multi-stage build per ridurre size immagine

# Stage 1: Builder
FROM python:3.11-slim as builder

WORKDIR /app

# Installa compiler tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copia requirements
COPY requirements.txt .

# Crea virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Installa Python packages
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# Stage 2: Runtime
FROM python:3.11-slim

WORKDIR /app

# Installa runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copia virtual environment da builder
COPY --from=builder /opt/venv /opt/venv

# Setta PATH
ENV PATH="/opt/venv/bin:$PATH"

# Copia codice applicazione
COPY . .

# Crea directory necessarie
RUN mkdir -p data/categories/train data/categories/validation \
    data/components/train data/components/validation \
    models_saved/categories models_saved/components \
    logs

# Expose ports
EXPOSE 8501 8502 6006

# Default command - Training Categories
CMD ["python", "scripts/train_categories.py"]
