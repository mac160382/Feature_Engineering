# syntax=docker/dockerfile:1
ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    SMARTRETAIL_ENV_FILE=/app/config/runtime.env

LABEL org.opencontainers.image.title="Smart Retail Periodic Service" \
      org.opencontainers.image.description="RabbitMQ listener and forecast pipeline 02-03-04"

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --requirement requirements.txt

COPY *.py ./

RUN groupadd --gid 10001 smartretail \
    && useradd --uid 10001 --gid smartretail --create-home smartretail \
    && mkdir -p \
        /app/config \
        /SmartRetail/input/periodic_sales/incoming \
        /SmartRetail/input/periodic_sales/archive \
        /SmartRetail/output \
        /SmartRetail/artifacts \
        /SmartRetail/test/periodic_sales \
    && chown -R smartretail:smartretail /app /SmartRetail

USER smartretail

HEALTHCHECK --interval=30s --timeout=15s --start-period=30s --retries=3 \
    CMD ["python", "smart_retail_healthcheck.py"]

CMD ["python", "smart_retail_rabbitmq_listener.py", "--production", "--env-file", "/app/config/runtime.env"]
