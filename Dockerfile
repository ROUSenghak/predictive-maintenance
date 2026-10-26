# Multi-platform index verified against Docker Hub on 2026-10-26.
# Both targets use the same inference runtime; neither installs the research package.
FROM python:3.13.15-slim-bookworm@sha256:2325bb286ec344af3e5898cc224b5844e2707ac6e26b1632516fd3edc84a5e26 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    PREDICTIVE_MAINTENANCE_ROOT=/app \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home appuser

COPY requirements-inference.txt ./
# Require wheels: unsupported architectures/versions fail instead of silently
# compiling a different numerical stack. Preserve the frozen dependency pins.
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-inference.txt \
    && python -m pip check

FROM runtime AS api
# Startup verifies every source path listed in freeze.json, including research
# modules that are retained for integrity checks but never imported for training.
COPY src/fd001/ ./src/fd001/
COPY api/ ./api/
COPY artifacts/frozen/ ./artifacts/frozen/
USER appuser
RUN python -c "from pathlib import Path; from fd001.inference_runtime import verify_inference_bundle; verify_inference_bundle(Path('/app'), Path('/app/artifacts/frozen'))"
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=5s --start-period=30s --retries=12 \
    CMD ["python", "-c", "import json, urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); assert r.status == 200 and json.load(r) == {'status': 'ok'}"]
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "15"]

FROM runtime AS ui
COPY app/ ./app/
COPY src/fd001/__init__.py src/fd001/data.py ./src/fd001/
COPY data/raw/cmapss_data/train_FD001.txt ./data/raw/cmapss_data/train_FD001.txt
ENV PREDICTIVE_MAINTENANCE_API_URL=http://api:8000 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=5s --timeout=5s --start-period=30s --retries=12 \
    CMD ["python", "-c", "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3); assert r.status == 200 and r.read().strip() == b'ok'"]
CMD ["python", "-m", "streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]
