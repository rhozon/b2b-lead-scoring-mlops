# Scoring service and batch tasks. The champion model is baked in at build time (model/, written
# by scripts/ci_registry_from_pin.py), so an image tag names one model version.
#
#   docker build -t lead-scorer .
#   docker run -p 8000:8000 lead-scorer

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY deploy/requirements-image.txt /tmp/requirements.txt
RUN python -m venv /venv && /venv/bin/pip install -r /tmp/requirements.txt

FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin app
COPY --from=build /venv /venv
WORKDIR /app
COPY configs/ configs/
COPY public/susb_firms.csv public/susb_firms.csv
COPY leadflow/ leadflow/
COPY warehouse/models/staging/ warehouse/models/staging/
COPY model/ model/
ENV PATH=/venv/bin:$PATH \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LEADS_MODEL_DIR=/app/model \
    LEADS_DATA=/data
USER 10001
EXPOSE 8000
CMD ["uvicorn", "leadflow.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
