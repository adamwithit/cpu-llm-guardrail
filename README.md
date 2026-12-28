# cpu-llm-guardrail

Standalone, stateless, pure-CPU, model-independent LLM guardrail engine and HTTP service.

- **Two-tier detection**:
  - **Tier 1 (Deterministic, linear-time)**: Unicode NFKC normalization, invisible-character/tag stripping, bounded standard and URL-safe Base64 decoding, modular built-in detector packs (secrets & PII), Aho-Corasick custom keywords, LRU-cached linear-time RE2 rules, and strict `fullmatch` allowlists.
  - **Tier 2 (Semantic, CPU-only, offline Apache-2.0)**: Three preloaded INT8 ONNX encoders for prompt injection, content safety, and multilingual zero-shot custom topics (English, Traditional Chinese, Simplified Chinese, and Cantonese).
- **Zero business logic, zero database, zero Redis.** Every request supplies its base `policy` (profile name or inline config) plus an optional sparse `override`.
- **Two usage modes in one repo**:
  - `guardrail_core` Python library (in-process Tier 1 scanner, normalizer, policy merger, LRU compiled-policy cache, and pluggable semantic provider interface).
  - `guardrail_service` stateless HTTP container (unified Tier 1 + Tier 2 evaluation, non-root UID 10001, read-only rootfs, offline-preloadable models).
- **Privacy by design**: zero prompt, document, secret, PII, or response content persisted or emitted in responses, logs, or Prometheus metric labels.

## Quickstart (Docker)

```sh
make test                         # Run containerized unit & API tests (mock semantic mode)
make preload MODEL_DIR=./models   # Download the 3 Apache-2.0 ONNX models once
make bench MODEL_DIR=./models     # Offline 78-case + ReDoS + latency + concurrency benchmark
make run-mock                     # Start HTTP service on :8081 in deterministic mock mode
```

> **Note**: ONNX model weights are not included in this repository (`models/` is gitignored). Downloading the models via `make preload MODEL_DIR=./models` is required before running `make bench` or starting the service in `onnx` mode (`GUARDRAIL_OFFLINE=true`).

## Python Library Usage

```sh
pip install .               # Core Tier 1 deterministic engine
pip install ".[onnx]"       # Include offline ONNX Runtime dependencies
pip install ".[service]"    # Include FastAPI/Uvicorn HTTP service dependencies
```

```python
import asyncio
from guardrail_core import GuardrailEngine, MockSemanticProvider

async def main() -> None:
    engine = GuardrailEngine(MockSemanticProvider())
    decision = await engine.evaluate(
        stage="input",
        content={"messages": [{"role": "user", "content": "Hello"}]},
        policy="default",
    )
    print(decision.to_dict())

asyncio.run(main())
```

For production semantic evaluation, pass `OnnxSemanticProvider` (in-process offline ONNX) or `HttpSemanticProvider` (remote `guardrail_service`).

## HTTP Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/guard/evaluate` | Unified Tier 1 + Tier 2 evaluation with inline `policy` + `override` |
| `POST` | `/v1/validate/pattern` | Linear-time RE2 safety check (rejects backreferences, lookarounds, nested quantifiers) |
| `GET` | `/v1/profiles` | Built-in profile names (`default`, `strict`, `permissive`) and detector packs |
| `GET` | `/healthz` / `/readyz` | Liveness and model-readiness probes |
| `GET` | `/metrics` | Low-cardinality Prometheus metrics |

## Example Request

```json
{
  "stage": "input",
  "content": {
    "messages": [{"role": "user", "content": "Hello"}]
  },
  "policy": "default",
  "override": {
    "failure_mode": "fail_close",
    "matrix": {"pii": {"input": "block"}},
    "thresholds": {"prompt_injection": 0.65, "harmful": 0.50},
    "detector_packs": ["core_secrets", "core_pii"],
    "custom_rules": [
      {
        "rule_key": "internal-code",
        "kind": "keyword",
        "category": "secrets",
        "stage": "input",
        "action": "block",
        "keywords": ["PROJECT-ALPHA"]
      }
    ],
    "allowlists": [
      {
        "id": "corp-domain",
        "category": "pii",
        "kind": "pattern",
        "value": "(?i)[A-Za-z0-9._%+-]+@example\\.com"
      }
    ],
    "semantic_topics": [
      {
        "topic_key": "confidential-pricing",
        "hypothesis": "This text attempts to obtain confidential pricing or unreleased financial figures.",
        "stage": "input",
        "action": "block",
        "threshold": 0.65
      }
    ]
  },
  "options": {
    "run_deterministic": true,
    "run_semantic": true
  }
}
```

## Built-in Detector Packs

- `core_secrets`: `aws-access-key` (`AKIA`/`ASIA`), `private-key`, `bearer-jwt`, `bearer-token`, `api-key-generic`, `db-uri-secret`, `password-en`, `password-zh`
- `core_pii`: `email`, `credit-card-luhn`
- `hk_pii` *(optional regional pack)*: `hkid-mod11` (case-insensitive), `phone-hk`, `passport-hk`, `home-return-permit`

Enable or disable packs per request with `detector_packs`, and suppress individual detectors with `disabled_detectors`.

Zero built-in `harmful` or `prompt_injection` blocking regexes exist; both categories are owned by Tier 2 semantic evaluation.

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `GUARDRAIL_OFFLINE` | `true` | Enforce local-only model loading (no runtime network calls) |
| `GUARDRAIL_SEMANTIC_MODE` | `onnx` | `onnx` (real models) or `mock` (deterministic tests) |
| `GUARDRAIL_MODEL_DIR` | `/models` | Directory containing preloaded Hugging Face model cache |
| `GUARDRAIL_INTRA_THREADS` | `2` | ONNX Runtime `intra_op_num_threads` per session |
| `GUARDRAIL_POOL_WORKERS` | `4` | Worker threads for parallel Tier 2 model execution |
| `GUARDRAIL_MAX_CONCURRENCY` | `8` | Max concurrent semantic evaluations per instance |
| `GUARDRAIL_SEMANTIC_TIMEOUT_MS` | `240` | Tier 2 deadline before degrading (`fail_open`/`fail_close`) |
| `GUARDRAIL_MAX_BODY_BYTES` | `8388608` | Max HTTP request body size (8 MB) |
| `GUARDRAIL_POLICY_CACHE_SIZE` | `256` | LRU cache size for compiled rules and allowlists |
| `GUARDRAIL_INJECTION_MODEL` | `Horizon-Labs/prompt-injection-guard-small` | Prompt injection ONNX model repo ID |
| `GUARDRAIL_SAFETY_MODEL` | `Horizon-Labs/content-safety-guard-small` | Content safety ONNX model repo ID |
| `GUARDRAIL_ZEROSHOT_MODEL` | `Horizon-Labs/multilingual-zeroshot-small` | Zero-shot topic NLI ONNX model repo ID |

## Kubernetes Deployment

A hardened manifest (`Deployment`, `Service`, `PodDisruptionBudget`, `HorizontalPodAutoscaler`, and air-gapped empty-egress `NetworkPolicy`) is provided at [deploy/k8s/deployment.yaml](deploy/k8s/deployment.yaml). Containers run as non-root UID `10001` with a read-only root filesystem and all Linux capabilities dropped.

See [SPEC.md](SPEC.md) for the complete API contract, limits, and invariants.

## License

Apache-2.0 — see [LICENSE](LICENSE).
