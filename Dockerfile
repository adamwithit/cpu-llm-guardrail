FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    GUARDRAIL_MODEL_DIR=/models \
    GUARDRAIL_OFFLINE=true \
    GUARDRAIL_SEMANTIC_MODE=onnx \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 guardrail \
    && useradd --uid 10001 --gid 10001 --no-create-home guardrail \
    && mkdir -p /models /tmp \
    && chown -R 10001:10001 /models

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[service]"

USER 10001:10001
EXPOSE 8081
CMD ["uvicorn", "guardrail_service.main:app", "--host", "0.0.0.0", "--port", "8081"]
