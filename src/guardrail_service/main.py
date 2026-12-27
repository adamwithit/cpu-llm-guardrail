"""Stateless pure-CPU Guardrail HTTP Service (Tier 1 + Tier 2, policy-in-request)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager, suppress
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, ValidationError

from guardrail_core.detectors import DETECTOR_IDS_BY_PACK
from guardrail_core.engine import GuardrailEngine
from guardrail_core.policy import BASE_PROFILES
from guardrail_core.semantic import (
    MockSemanticProvider,
    OnnxSemanticProvider,
    OnnxSemanticRuntime,
    SemanticProvider,
)
from guardrail_core.validation import validate_pattern

log = logging.getLogger("guardrail_service")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

_JSON_THREAD_THRESHOLD_BYTES = 65_536

EVAL_TOTAL = Counter(
    "guardrail_evaluations_total",
    "Guardrail evaluation decisions",
    ["stage", "action", "tier"],
)
DEGRADED_TOTAL = Counter(
    "guardrail_degraded_total",
    "Semantic tier degradation events",
    ["mode", "reason"],
)
CACHE_TOTAL = Counter(
    "guardrail_policy_cache_total",
    "Compiled policy cache lookups",
    ["result"],
)
HITS_TOTAL = Counter(
    "guardrail_hits_total",
    "Guardrail rule hits",
    ["stage", "category", "tier", "action"],
)
TIER_SECONDS = Histogram(
    "guardrail_tier_seconds",
    "Guardrail evaluation latency by tier",
    ["tier", "stage"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.18, 0.25, 0.5, 1.0),
)


class EvaluateOptions(BaseModel):
    run_deterministic: bool = True
    run_semantic: bool = True
    prompt_context: str = Field("", max_length=4_000)
    content_format: Literal[
        "auto", "raw", "zones", "openai_chat", "openai_completion", "openai_embeddings", "rerank"
    ] = "auto"


class GuardEvaluateRequest(BaseModel):
    stage: Literal["input", "output"] = "input"
    content: dict[str, Any] | str
    policy: str | dict[str, Any] | None = "default"
    override: dict[str, Any] | None = None
    options: EvaluateOptions = Field(default_factory=EvaluateOptions)


class PatternValidateRequest(BaseModel):
    pattern: str = Field(..., min_length=1, max_length=1024)


def _safe_validation_detail(exc: ValidationError | RequestValidationError) -> str:
    """Format Pydantic validation errors with location and message only — never echoing input values."""
    parts: list[str] = []
    errors = exc.errors(include_url=False, include_input=False) if isinstance(exc, ValidationError) else exc.errors()
    for err in errors[:10]:
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = str(err.get("msg") or "invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) or "invalid request"


def _payload_too_large() -> JSONResponse:
    return JSONResponse(
        {"error": {"code": "payload_too_large", "message": "Request body exceeds max limit"}},
        status_code=413,
    )


async def _read_bounded_body(request: Request, max_body_bytes: int) -> bytes | None:
    cl_header = request.headers.get("content-length")
    if cl_header is not None:
        try:
            if int(cl_header) > max_body_bytes:
                return None
        except ValueError:
            pass
    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > max_body_bytes:
            return None
    return bytes(buf)


def create_app(semantic_provider: SemanticProvider | None = None) -> FastAPI:
    max_body_bytes = int(os.environ.get("GUARDRAIL_MAX_BODY_BYTES", str(8 * 1024 * 1024)))
    semantic_mode = os.environ.get("GUARDRAIL_SEMANTIC_MODE", "onnx").lower()
    semantic_timeout_ms = int(os.environ.get("GUARDRAIL_SEMANTIC_TIMEOUT_MS", "240"))
    cache_maxsize = int(os.environ.get("GUARDRAIL_POLICY_CACHE_SIZE", "256"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_task: asyncio.Task[None] | None = None
        if semantic_provider is not None:
            provider = semantic_provider
        elif semantic_mode == "mock":
            provider = MockSemanticProvider()
        else:
            runtime = OnnxSemanticRuntime()
            provider = OnnxSemanticProvider(runtime)

            async def _load_models() -> None:
                await asyncio.to_thread(runtime.load)
                if not runtime.ready:
                    log.error("semantic models failed to load: %s", runtime.error)

            load_task = asyncio.create_task(_load_models())

        app.state.semantic = provider
        app.state.engine = GuardrailEngine(
            provider,
            cache_maxsize=cache_maxsize,
            semantic_timeout_ms=semantic_timeout_ms,
        )
        try:
            yield
        finally:
            if load_task is not None and not load_task.done():
                load_task.cancel()
                with suppress(asyncio.CancelledError):
                    await load_task
            await provider.aclose()

    app = FastAPI(
        title="Standalone CPU LLM Guardrail Service",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse({"detail": _safe_validation_detail(exc)}, status_code=400)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "service": "guardrail"}

    @app.get("/readyz")
    async def readyz(request: Request):
        ok = await request.app.state.semantic.healthy()
        if not ok:
            return JSONResponse({"status": "not_ready", "mode": semantic_mode}, status_code=503)
        return {"status": "ok", "mode": semantic_mode}

    @app.get("/metrics")
    async def metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/profiles")
    async def profiles():
        return {
            "profiles": BASE_PROFILES,
            "detector_packs": DETECTOR_IDS_BY_PACK,
        }

    @app.post("/v1/validate/pattern")
    async def validate_pattern_endpoint(body: PatternValidateRequest):
        try:
            validate_pattern(body.pattern)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"valid": True}

    @app.post("/v1/guard/evaluate")
    async def evaluate(request: Request):
        raw = await _read_bounded_body(request, max_body_bytes)
        if raw is None:
            return _payload_too_large()

        if raw:
            try:
                parsed = (
                    await asyncio.to_thread(json.loads, raw)
                    if len(raw) > _JSON_THREAD_THRESHOLD_BYTES
                    else json.loads(raw)
                )
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="invalid JSON payload") from exc
        else:
            parsed = {}

        try:
            body = GuardEvaluateRequest.model_validate(parsed)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=_safe_validation_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        engine: GuardrailEngine = request.app.state.engine
        try:
            decision = await engine.evaluate(
                stage=body.stage,
                content=body.content,
                content_format=body.options.content_format,
                policy=body.policy,
                override=body.override,
                run_deterministic=body.options.run_deterministic,
                run_semantic=body.options.run_semantic,
                prompt_context=body.options.prompt_context,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=_safe_validation_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - never echo request content on error
            log.error("guardrail evaluation error: %s", type(exc).__name__)
            raise HTTPException(status_code=500, detail="guardrail evaluation failed") from exc

        EVAL_TOTAL.labels(decision.stage, decision.action, decision.tier).inc()
        CACHE_TOTAL.labels("hit" if decision.cache_hit else "miss").inc()
        for h in decision.hits:
            HITS_TOTAL.labels(decision.stage, h.category, h.tier, h.action).inc()
        if decision.t1_ms > 0:
            TIER_SECONDS.labels("deterministic", decision.stage).observe(decision.t1_ms / 1000.0)
        if decision.t2_ms > 0:
            TIER_SECONDS.labels("semantic", decision.stage).observe(decision.t2_ms / 1000.0)
        if decision.total_ms > 0:
            TIER_SECONDS.labels("total", decision.stage).observe(decision.total_ms / 1000.0)
        if decision.degraded:
            DEGRADED_TOTAL.labels(decision.failure_mode_applied, decision.degraded_reason or "error").inc()
            if decision.failure_mode_applied == "fail_close":
                return JSONResponse(
                    {
                        **decision.to_dict(),
                        "error": {
                            "code": "guardrail_unavailable",
                            "message": "Semantic guardrail evaluation unavailable",
                        },
                    },
                    status_code=503,
                )
        return decision.to_dict()

    return app


app = create_app()
