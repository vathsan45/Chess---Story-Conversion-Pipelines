# syntax=docker/dockerfile:1
FROM python:3.10-slim

# Stockfish is a hard runtime dependency (src/utils.py resolves STOCKFISH_PATH
# via `shutil.which`), so it must be present on PATH inside the image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Render (and most PaaS hosts) inject PORT at runtime; utils.py already reads it.
ENV PORT=5001
EXPOSE 5001

# Single worker: the app keeps the in-memory `jobs` dict on one process, so
# multiple gunicorn workers would silently lose job state across requests.
# Threads give concurrency for the background job threads + request handling.
CMD ["sh", "-c", "gunicorn chess_emo_app:app --workers 1 --threads 8 --timeout 900 --bind 0.0.0.0:${PORT}"]
