"""Unified two-tier GuardrailEngine orchestrator (zero DB, zero tenant logic)."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .deterministic import DeterministicEngine, extract_candidate_windows
from .normalizer import (
    NormalizedInput,
    _clean_text,
    estimate_tokens,
    extract_input,
    extract_output,
    normalize_text,
)
from .policy import (
    ACTION_ORDER,
    CompiledPolicyCache,
    PolicyConfig,
    PolicyOverride,
    resolve_policy,
)
from .semantic import (
    SemanticProvider,
    SemanticTimeoutError,
    SemanticUnavailableError,
)

log = logging.getLogger("guardrail_core.engine")


@dataclass
class Hit:
    category: str
    rule_id: str
    tier: str = "deterministic"
    zone: str = "input"
    action: str = "none"
    score: float | None = None
    labels: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "category": self.category,
            "rule_id": self.rule_id,
            "tier": self.tier,
            "zone": self.zone,
            "action": self.action,
        }
        if self.score is not None:
            out["score"] = round(self.score, 4)
        if self.labels:
            out["labels"] = list(self.labels)
        return out


@dataclass
class EvaluationDecision:
    stage: str
    action: str
    blocked: bool
    tier: str
    hits: list[Hit] = field(default_factory=list)
    warning_categories: list[str] = field(default_factory=list)
    degraded: bool = False
    degraded_reason: str | None = None
    failure_mode_applied: str = "fail_open"
    estimated_tokens: int = 0
    policy_hash: str = ""
    cache_hit: bool = False
    t1_ms: float = 0.0
    t2_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "action": self.action,
            "blocked": self.blocked,
            "tier": self.tier,
            "hits": [h.to_dict() for h in self.hits],
            "warning_categories": self.warning_categories,
            "degraded": self.degraded,
            "degraded_reason": self.degraded_reason,
            "failure_mode_applied": self.failure_mode_applied,
            "estimated_tokens": self.estimated_tokens,
            "policy_hash": self.policy_hash,
            "cache_hit": self.cache_hit,
            "latency_ms": {
                "t1": round(self.t1_ms, 2),
                "t2": round(self.t2_ms, 2),
                "total": round(self.total_ms, 2),
            },
        }


def highest_action(actions: list[str]) -> str:
    best = "none"
    for action in actions:
        if ACTION_ORDER.get(action, 0) > ACTION_ORDER[best]:
            best = action
    return best


def _extract_all_windows(parsed_in: NormalizedInput, max_windows: int = 4) -> list[str]:
    if parsed_in.preextracted_windows:
        return parsed_in.preextracted_windows[:max_windows]

    bg_w = (
        extract_candidate_windows(parsed_in.background_docs, pad=300, max_windows=max_windows)
        if parsed_in.background_docs
        else []
    )
    sys_w = (
        extract_candidate_windows(parsed_in.system_text, pad=300, max_windows=max_windows)
        if parsed_in.system_text
        else []
    )
    # user_turn head, middle trigger window, and tail are covered directly by user_chunks in Tier 2.
    return (bg_w + sys_w)[:max_windows]


class GuardrailEngine:
    """Stateless orchestrator combining normalization, Tier 1, Tier 2, and LRU policy cache."""

    def __init__(
        self,
        semantic: SemanticProvider,
        *,
        cache_maxsize: int = 256,
        semantic_timeout_ms: int = 240,
    ) -> None:
        self.semantic = semantic
        self.deterministic = DeterministicEngine()
        self.cache = CompiledPolicyCache(maxsize=cache_maxsize)
        self.semantic_timeout_s = max(semantic_timeout_ms / 1000.0, 0.01)

    async def evaluate(
        self,
        *,
        stage: str,
        content: dict[str, Any] | str,
        content_format: str = "auto",
        policy: str | dict[str, Any] | PolicyConfig | None = None,
        override: dict[str, Any] | PolicyOverride | None = None,
        run_deterministic: bool = True,
        run_semantic: bool = True,
        prompt_context: str = "",
    ) -> EvaluationDecision:
        total_start = time.perf_counter()
        if stage not in ("input", "output"):
            raise ValueError(f"invalid stage '{stage}' (expected 'input' or 'output')")

        resolved = resolve_policy(policy, override)
        compiled, cache_hit = self.cache.get_or_compile(resolved)

        if stage == "output":
            raw_out = extract_output(content)
            norm_out, decoded = await asyncio.to_thread(normalize_text, raw_out)
            if content_format == "zones" and isinstance(content, dict):
                extra_ds = content.get("decoded_snippets")
                if isinstance(extra_ds, list):
                    for s in extra_ds:
                        if isinstance(s, str) and s:
                            decoded.append(_clean_text(s))
            est_tokens = estimate_tokens(raw_out)
            parsed_in = NormalizedInput("", "", "", decoded, len(decoded), est_tokens)
        else:
            parsed_in = await asyncio.to_thread(extract_input, content, content_format)
            norm_out = ""
            est_tokens = parsed_in.estimated_tokens

        hits: list[Hit] = []
        bg_windows: list[str] = []
        t1_ms = 0.0
        t2_ms = 0.0
        degraded = False
        degraded_reason: str | None = None

        if run_deterministic:
            t1_start = time.perf_counter()

            def _run_t1() -> tuple[list[Hit], list[str]]:
                out: list[Hit] = []
                seen_zone_rule: set[tuple[str, str, str]] = set()

                def _append_hits(zone_text: str, *, scan_stage: str, zone: str) -> None:
                    if not zone_text:
                        return
                    for dh in self.deterministic.scan(
                        zone_text,
                        stage=scan_stage,
                        zone=zone,
                        resolved=resolved,
                        compiled=compiled,
                    ):
                        key = (dh.category, dh.rule_id, dh.zone)
                        if key in seen_zone_rule:
                            continue
                        seen_zone_rule.add(key)
                        out.append(Hit(dh.category, dh.rule_id, dh.tier, dh.zone, dh.action))

                if stage == "output":
                    _append_hits(norm_out, scan_stage="output", zone="output")
                    return out, []

                _append_hits(parsed_in.user_turn, scan_stage="input", zone="user_turn")
                _append_hits(parsed_in.prior_user_turns, scan_stage="input", zone="user_turn")
                _append_hits(parsed_in.background_docs, scan_stage="input", zone="background_docs")
                _append_hits(parsed_in.system_text, scan_stage="input", zone="system")
                windows = _extract_all_windows(parsed_in)
                return out, windows

            hits, bg_windows = await asyncio.to_thread(_run_t1)
            t1_ms = (time.perf_counter() - t1_start) * 1000.0
        elif stage == "input":
            bg_windows = await asyncio.to_thread(_extract_all_windows, parsed_in)

        t1_blocked = highest_action([h.action for h in hits]) == "block"
        if run_semantic and not t1_blocked:
            inj_action = resolved.category_action("prompt_injection", stage)
            unsafe_action = resolved.category_action("harmful", stage)
            topics = resolved.active_topics(stage)
            need_inj = inj_action != "none"
            need_safe = unsafe_action != "none"
            need_topics = bool(topics)
            has_text = (
                bool(norm_out or parsed_in.decoded_snippets)
                if stage == "output"
                else bool(
                    parsed_in.user_turn
                    or parsed_in.prior_user_turns
                    or bg_windows
                    or parsed_in.decoded_snippets
                )
            )
            if (need_inj or need_safe or need_topics) and has_text:
                norm_ctx = ""
                if prompt_context:
                    ctx_cleaned, _ = await asyncio.to_thread(normalize_text, prompt_context)
                    norm_ctx = ctx_cleaned[:400]
                t2_start = time.perf_counter()
                deadline = time.perf_counter() + self.semantic_timeout_s
                try:
                    sem = await asyncio.wait_for(
                        self.semantic.evaluate(
                            stage=stage,
                            user_turn=parsed_in.user_turn if stage == "input" else "",
                            background_windows=bg_windows if stage == "input" else [],
                            decoded_snippets=parsed_in.decoded_snippets,
                            output_text=norm_out if stage == "output" else "",
                            prompt_context=norm_ctx,
                            topics=topics,
                            prior_user_turns=parsed_in.prior_user_turns if stage == "input" else "",
                            run_injection=need_inj,
                            run_safety=need_safe,
                            deadline=deadline,
                        ),
                        timeout=self.semantic_timeout_s,
                    )
                    t2_ms = (time.perf_counter() - t2_start) * 1000.0
                    if need_inj and sem.injection_score >= resolved.inj_threshold:
                        hits.append(
                            Hit(
                                category="prompt_injection",
                                rule_id="semantic-prompt-injection",
                                tier="semantic",
                                zone=sem.injection_zone or stage,
                                action=inj_action,
                                score=sem.injection_score,
                            )
                        )
                    if need_safe and sem.unsafe_score >= resolved.unsafe_threshold:
                        hits.append(
                            Hit(
                                category="harmful",
                                rule_id="semantic-content-safety",
                                tier="semantic",
                                zone=stage,
                                action=unsafe_action,
                                score=sem.unsafe_score,
                                labels=sem.unsafe_categories or None,
                            )
                        )
                    for th in sem.topic_hits:
                        hits.append(
                            Hit(
                                category="custom_topic",
                                rule_id=f"topic:{th.topic_key}",
                                tier="semantic",
                                zone="output" if stage == "output" else "user_turn",
                                action=th.action,
                                score=th.score,
                            )
                        )
                    if sem.partial_timeout and highest_action([h.action for h in hits]) != "block":
                        degraded = True
                        degraded_reason = "timeout"
                except (asyncio.TimeoutError, SemanticTimeoutError):
                    t2_ms = (time.perf_counter() - t2_start) * 1000.0
                    degraded = True
                    degraded_reason = "timeout"
                except SemanticUnavailableError:
                    t2_ms = (time.perf_counter() - t2_start) * 1000.0
                    degraded = True
                    degraded_reason = "unavailable"
                except Exception as exc:  # noqa: BLE001 - never leak request content on runtime error
                    t2_ms = (time.perf_counter() - t2_start) * 1000.0
                    log.error("semantic evaluation unexpected error: %s", type(exc).__name__)
                    degraded = True
                    degraded_reason = "error"

        action = highest_action([h.action for h in hits])
        tiers = {h.tier for h in hits}
        tier = "mixed" if len(tiers) > 1 else (next(iter(tiers)) if tiers else "deterministic")
        warning_categories = sorted({h.category for h in hits if h.action in ("warn", "block")})
        blocked = action == "block" or (degraded and resolved.failure_mode == "fail_close")
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return EvaluationDecision(
            stage=stage,
            action=action,
            blocked=blocked,
            tier=tier,
            hits=hits,
            warning_categories=warning_categories,
            degraded=degraded,
            degraded_reason=degraded_reason,
            failure_mode_applied=resolved.failure_mode,
            estimated_tokens=est_tokens,
            policy_hash=resolved.policy_hash,
            cache_hit=cache_hit,
            t1_ms=t1_ms,
            t2_ms=t2_ms,
            total_ms=total_ms,
        )
