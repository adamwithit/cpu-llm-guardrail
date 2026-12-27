# SPEC — cpu-llm-guardrail

## 1. Purpose & Boundary

`cpu-llm-guardrail` is a stateless, pure-CPU, model-independent LLM guardrail engine. It owns normalization, Tier 1 deterministic detection, Tier 2 offline multilingual semantic evaluation, policy merging, and compiled-policy caching. It does **not** own tenants, applications, RBAC, databases, rate limits, quotas, or audit storage.

## 2. Core Design

- **Tier 1 (Deterministic, linear-time)**:
  - Unicode NFKC normalization, expanded invisible-character stripping (including Unicode Tags `U+E0000–U+E007F` and variation selectors), and bounded standard/URL-safe Base64 decoding (max 64 attempts, max 8 decodes, max 2,048 chars per blob, min 9 decoded bytes) with post-decode re-normalization returning `decoded_snippets` separately so long turns never truncate decoded payloads.
  - Message extraction covers `content`, `refusal`, `reasoning_content`, `tool_calls[].function.{name,arguments}`, legacy `function_call.{name,arguments}`, OpenAI `developer` role (mapped to `system_text`), and prior `user` turns (`prior_user_turns`). The entire final `user` message remains in `user_turn` (never demoted to `background_docs`).
  - CJK-aware UTF-8 byte-diff token estimation (computed for both `input` and `output`).
  - Modular built-in detector packs: `core_secrets`, `core_pii`, and optional regional pack `hk_pii` (case-insensitive HKID mod-11 including parenthesized, hyphenated, and context-anchored unparenthesized forms; digit-boundary HK phone rejecting numbers flanked by digit groups; context-anchored passport and HRP).
  - Custom keyword (Aho-Corasick) and RE2 pattern rules (LRU-cached structural validator); strict `fullmatch` allowlists preserving original case for keyword matches.
  - Non-blocking two-tier bilingual/Cantonese/Simplified-Chinese soft-trigger candidate window extraction (`±300` chars, full-text cluster scoring up to `max_matches=200`, selecting top `max_windows=4` with even tie-breaking, trimmed around the core trigger to `<= 220` tokens).
  - Zero built-in `harmful` or `prompt_injection` blocking regexes.
- **Tier 2 (Semantic, CPU-only, offline Apache-2.0)**:
  - Three preloaded INT8 ONNX `mmBERT-small` encoders: prompt injection, content safety, and multilingual zero-shot NLI (English, Traditional Chinese, Simplified Chinese, Cantonese).
  - Exact-match-first label index resolution excluding negated prefixes (`not_`, `non_`) so `not_entailment` is never selected as `entailment`.
  - Parallel ONNX execution (configurable `GUARDRAIL_POOL_WORKERS=4`, `GUARDRAIL_INTRA_THREADS=2`) keeping short `user_turn` chunks separate from long `background_windows` so dynamic padding never slows the short turn.
  - Token-aware chunking (`<= ~160` tokens per chunk): combines short user turns, prior turns, and decoded snippets into a single chunk when possible; splits longer inputs into head, optional middle trigger window, tail, prior tail, and decoded snippets. Strips already-decoded raw Base64 blobs before semantic chunking to avoid wasting token budget on BPE subword noise.
  - Single compact zero-shot target (`<= ~160` tokens, prioritizing tail, decoded snippets, prior user turns, and head) so zero-shot NLI executes strictly `1 × n_topics` pairs.
  - Monotonic deadline propagation prevents zombie inference after timeout, and partial-timeout preservation retains already-completed `block` hits when a slower model exceeds the deadline.
  - Skips disabled semantic models (`"off"`), reports injection zone (`user_turn`, `background_docs`, or `output`), and surfaces safety category `labels` when returned by the model.
  - Bounded concurrency semaphore (`GUARDRAIL_MAX_CONCURRENCY=8`).
- **Policy-in-request + LRU compiled cache**:
  - Supports named base profiles (`default`, `strict`, `permissive`) or full inline policy objects, plus optional sparse `override`.
  - Actions: `off`, `log`, `warn`, `block` (precedence `block > warn > log > off/none`). `default` and `permissive` set `prompt_injection.output` to `off`; `strict` evaluates prompt injection on output (`block`).
  - Failure modes: `fail_open` (default) or `fail_close` (returns HTTP 503 `guardrail_unavailable` on semantic degradation, including unexpected runtime errors).
  - `policy_hash` is a 32-char SHA-256 hash of the **full effective policy** (`matrix`, `thresholds`, `detector_packs`, `disabled_detectors`, `failure_mode`, enabled `custom_rules`, `allowlists`, and `semantic_topics`). The thread-safe LRU compiled-policy cache (default 256 entries) is keyed separately by `compiled_hash` over enabled custom rules and allowlists so matrix/threshold tweaks still hit the compiled cache.

## 3. Limits

| Limit | Default |
|---|---|
| Max HTTP body | 8 MB (`GUARDRAIL_MAX_BODY_BYTES`) |
| Semantic timeout | 240 ms (`GUARDRAIL_SEMANTIC_TIMEOUT_MS`) |
| Enabled semantic topics per request | 16 (max 64 total entries, max 512 chars per hypothesis) |
| Custom rules per request | 256 |
| Allowlist entries per request | 256 |
| Background candidate windows | 4 (trimmed to `<= 220` tokens each) |
| Policy LRU cache size | 256 (`GUARDRAIL_POLICY_CACHE_SIZE`) |

## 4. API Contract

### `POST /v1/guard/evaluate`
- **Request**: `{ stage: "input"|"output", content: string|object, policy?: string|PolicyConfig, override?: PolicyOverride, options?: { run_deterministic?: bool, run_semantic?: bool, prompt_context?: string, content_format?: string } }`
- **Response (200)**: `{ stage, action, blocked, tier, hits: [{category, rule_id, tier, zone, action, score?, labels?}], warning_categories, degraded, degraded_reason, failure_mode_applied, estimated_tokens, policy_hash, cache_hit, latency_ms: {t1, t2, total} }`
- **Errors**: `400` invalid JSON/policy/pattern/ReDoS/limit (sanitized without echoing input values); `413` body > 8 MB (rejected during streaming read / `Content-Length` check); `503` semantic degradation under `fail_close` (includes full decision metadata + `error.code="guardrail_unavailable"`).
- **Streaming output guidance**: When evaluating streamed LLM output chunks sequentially, callers should maintain a sliding-window overlap of ~128 chars (~32 tokens) between consecutive chunks so secrets, PII, or harmful phrases split across chunk boundaries are not missed.

### `POST /v1/validate/pattern`
- **Request**: `{ pattern: string }`
- **Response (200)**: `{ valid: true }` | **400** with safety violation detail.

### `GET /v1/profiles`
- **Response (200)**: `{ profiles, detector_packs }`.

### `GET /healthz`, `GET /readyz`, `GET /metrics`
- Low-cardinality Prometheus metrics: `guardrail_evaluations_total`, `guardrail_degraded_total`, `guardrail_policy_cache_total`, `guardrail_hits_total`, `guardrail_tier_seconds` (`deterministic`, `semantic`, `total`).

## 5. Privacy & Security Invariants

- Zero prompt, document, secret, PII, or response content persisted or emitted in responses, logs, or metric labels.
- No runtime network downloads in `GUARDRAIL_OFFLINE=true` mode.
- Non-root UID `10001`, read-only root filesystem, dropped Linux capabilities, empty egress NetworkPolicy.
