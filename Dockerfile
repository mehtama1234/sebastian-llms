FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SOVEREIGN_AUTH_MODE=open \
    SOVEREIGN_PORT=8000

WORKDIR /app

# Create non-root runtime user
RUN groupadd --system sovereign \
    && useradd --system --gid sovereign --create-home --home-dir /home/sovereign sovereign

# Install Python runtime & test dependencies first for layer caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy repository (excluding .agents/, .git/, __pycache__/, etc. via .dockerignore)
COPY --chown=sovereign:sovereign . /app

# Enforce read-only permissions on committed SQLite ledger so journal_mode=delete is never mutated
RUN if [ -f /app/topics/safe-hpo/results/master.db ]; then chmod 0444 /app/topics/safe-hpo/results/master.db; fi

USER sovereign

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, sys, urllib.request; port = os.environ.get('SOVEREIGN_PORT', '8000'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=3); sys.exit(0 if resp.status == 200 else 1)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${SOVEREIGN_PORT:-8000}\""]
