"""Offline model preloader for air-gapped Apache-2.0 CPU guardrail deployments."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from guardrail_core.semantic import EMBEDDING_REPO, INJECTION_REPO, SAFETY_REPO, ZEROSHOT_REPO

MODELS = tuple(m for m in (INJECTION_REPO, SAFETY_REPO, ZEROSHOT_REPO, EMBEDDING_REPO) if m)
FILES = (
    "onnx/model_quantized.onnx",
    "tokenizer.json",
    "config.json",
)


def main() -> None:
    cache_dir = os.environ.get("GUARDRAIL_MODEL_DIR") or os.environ.get("HF_HOME") or "/models"
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    for repo_id in MODELS:
        for filename in FILES:
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=cache_dir,
            )
            print(f"cached {repo_id}/{filename} -> {path}")


if __name__ == "__main__":
    main()
