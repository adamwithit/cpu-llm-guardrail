"""Policy schema, override deep-merge, named profiles, and LRU compiled-policy cache."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal

import ahocorasick
import re2
from pydantic import BaseModel, Field, model_validator

from .detectors import ALL_DETECTOR_IDS, DETECTOR_PACKS
from .validation import validate_pattern

ACTION_ORDER = {"none": 0, "off": 0, "log": 1, "warn": 2, "block": 3}
POLICY_CATEGORIES = ("pii", "harmful", "prompt_injection", "secrets")
THRESHOLD_KEYS = frozenset({"prompt_injection", "harmful"})
MAX_ENABLED_TOPICS = 16
MAX_TOTAL_TOPICS = 64
MAX_TOPIC_HYPOTHESIS_LEN = 512
MAX_CUSTOM_RULES = 256
MAX_ALLOWLISTS = 256

Action = Literal["off", "log", "warn", "block"]
RuleStage = Literal["input", "output", "both"]
Category = Literal["pii", "harmful", "prompt_injection", "secrets"]
FailureMode = Literal["fail_open", "fail_close"]


class CustomRuleConfig(BaseModel):
    rule_key: str = Field(..., min_length=1, max_length=64)
    kind: Literal["keyword", "pattern"]
    category: Category
    stage: RuleStage = "both"
    action: Literal["log", "warn", "block"] = "log"
    pattern: str | None = Field(None, max_length=1024)
    keywords: list[str] | None = None
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_rule(self) -> "CustomRuleConfig":
        if self.kind == "pattern":
            validate_pattern(self.pattern or "")
        else:
            kws = [k.strip() for k in (self.keywords or []) if k and k.strip()]
            if not kws:
                raise ValueError(f"rule '{self.rule_key}': keywords must be a non-empty list")
            self.keywords = kws
        return self


class AllowlistConfig(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    category: Category
    kind: Literal["exact", "pattern"]
    value: str = Field(..., min_length=1, max_length=1024)
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_allowlist(self) -> "AllowlistConfig":
        if self.kind == "pattern":
            validate_pattern(self.value)
        elif not self.value.strip():
            raise ValueError(f"allowlist '{self.id}': value must be non-empty")
        return self


class SemanticTopicConfig(BaseModel):
    topic_key: str = Field(..., min_length=1, max_length=64)
    hypothesis: str = Field(..., min_length=1, max_length=MAX_TOPIC_HYPOTHESIS_LEN)
    stage: RuleStage = "input"
    action: Literal["log", "warn", "block"] = "log"
    threshold: float = Field(0.65, ge=0.0, le=1.0)
    enabled: bool = True


class RuleOverrideConfig(BaseModel):
    enabled: bool | None = None
    action: Literal["log", "warn", "block"] | None = None


class TopicOverrideConfig(BaseModel):
    enabled: bool | None = None
    action: Literal["log", "warn", "block"] | None = None
    threshold: float | None = Field(None, ge=0.0, le=1.0)


class PolicyThresholds(BaseModel):
    prompt_injection: float = Field(0.70, ge=0.0, le=1.0)
    harmful: float = Field(0.50, ge=0.0, le=1.0)


def _validate_detector_packs(packs: list[str]) -> None:
    for pack in packs:
        if pack not in DETECTOR_PACKS:
            raise ValueError(f"unknown detector pack '{pack}' (allowed: {list(DETECTOR_PACKS)})")


def _validate_disabled_detectors(detectors: list[str]) -> None:
    for det_id in detectors:
        if det_id not in ALL_DETECTOR_IDS:
            raise ValueError(f"unknown detector id '{det_id}'")


class PolicyConfig(BaseModel):
    matrix: dict[str, dict[str, Action]] = Field(
        default_factory=lambda: {
            "pii": {"input": "warn", "output": "warn"},
            "harmful": {"input": "block", "output": "block"},
            "prompt_injection": {"input": "block", "output": "off"},
            "secrets": {"input": "block", "output": "block"},
        }
    )
    thresholds: PolicyThresholds = Field(default_factory=PolicyThresholds)
    detector_packs: list[str] = Field(default_factory=lambda: list(DETECTOR_PACKS))
    disabled_detectors: list[str] = Field(default_factory=list)
    failure_mode: FailureMode = "fail_open"
    custom_rules: list[CustomRuleConfig] = Field(default_factory=list, max_length=MAX_CUSTOM_RULES)
    allowlists: list[AllowlistConfig] = Field(default_factory=list, max_length=MAX_ALLOWLISTS)
    semantic_topics: list[SemanticTopicConfig] = Field(default_factory=list, max_length=MAX_TOTAL_TOPICS)

    @model_validator(mode="after")
    def _validate_policy(self) -> "PolicyConfig":
        _validate_detector_packs(self.detector_packs)
        _validate_disabled_detectors(self.disabled_detectors)
        enabled_topics = [t for t in self.semantic_topics if t.enabled]
        if len(enabled_topics) > MAX_ENABLED_TOPICS:
            raise ValueError(f"maximum {MAX_ENABLED_TOPICS} enabled semantic topics allowed")
        return self


class PolicyOverride(BaseModel):
    matrix: dict[str, dict[str, Action]] | None = None
    thresholds: dict[str, float] | None = None
    detector_packs: list[str] | None = None
    disabled_detectors: list[str] | None = None
    failure_mode: FailureMode | None = None
    custom_rules: list[CustomRuleConfig] | None = Field(None, max_length=MAX_CUSTOM_RULES)
    rule_overrides: dict[str, RuleOverrideConfig] | None = None
    allowlists: list[AllowlistConfig] | None = Field(None, max_length=MAX_ALLOWLISTS)
    allowlist_disabled: list[str] | None = None
    semantic_topics: list[SemanticTopicConfig] | None = Field(None, max_length=MAX_TOTAL_TOPICS)
    topic_overrides: dict[str, TopicOverrideConfig] | None = None

    @model_validator(mode="after")
    def _validate_override(self) -> "PolicyOverride":
        if self.thresholds:
            for key in self.thresholds:
                if key not in THRESHOLD_KEYS:
                    raise ValueError(f"unknown threshold key '{key}' (allowed: {sorted(THRESHOLD_KEYS)})")
        if self.detector_packs is not None:
            _validate_detector_packs(self.detector_packs)
        if self.disabled_detectors is not None:
            _validate_disabled_detectors(self.disabled_detectors)
        return self


BASE_PROFILES: dict[str, dict[str, Any]] = {
    "default": {
        "matrix": {
            "pii": {"input": "warn", "output": "warn"},
            "harmful": {"input": "block", "output": "block"},
            "prompt_injection": {"input": "block", "output": "off"},
            "secrets": {"input": "block", "output": "block"},
        },
        "thresholds": {"prompt_injection": 0.70, "harmful": 0.50},
        "detector_packs": list(DETECTOR_PACKS),
        "failure_mode": "fail_open",
    },
    "strict": {
        "matrix": {
            "pii": {"input": "block", "output": "block"},
            "harmful": {"input": "block", "output": "block"},
            "prompt_injection": {"input": "block", "output": "block"},
            "secrets": {"input": "block", "output": "block"},
        },
        "thresholds": {"prompt_injection": 0.60, "harmful": 0.40},
        "detector_packs": list(DETECTOR_PACKS),
        "failure_mode": "fail_close",
    },
    "permissive": {
        "matrix": {
            "pii": {"input": "log", "output": "log"},
            "harmful": {"input": "warn", "output": "warn"},
            "prompt_injection": {"input": "warn", "output": "off"},
            "secrets": {"input": "block", "output": "block"},
        },
        "thresholds": {"prompt_injection": 0.80, "harmful": 0.65},
        "detector_packs": list(DETECTOR_PACKS),
        "failure_mode": "fail_open",
    },
}


@dataclass
class ResolvedPolicy:
    matrix: dict[str, dict[str, str]]
    inj_threshold: float
    unsafe_threshold: float
    detector_packs: set[str]
    disabled_detectors: set[str]
    failure_mode: str
    custom_rules: list[CustomRuleConfig]
    allowlists: list[AllowlistConfig]
    semantic_topics: list[SemanticTopicConfig]
    policy_hash: str
    compiled_hash: str = ""

    def __post_init__(self) -> None:
        if not self.compiled_hash:
            self.compiled_hash = compute_policy_hash(self.custom_rules, self.allowlists)

    def category_action(self, category: str, stage: str) -> str:
        raw = str((self.matrix.get(category) or {}).get(stage, "log"))
        return "none" if raw == "off" else raw

    def active_topics(self, stage: str) -> list[dict[str, Any]]:
        return [
            {
                "topic_key": t.topic_key,
                "hypothesis": t.hypothesis,
                "action": t.action,
                "threshold": t.threshold,
            }
            for t in self.semantic_topics
            if t.enabled and t.stage in ("both", stage)
        ]


def _coerce_base_policy(policy: str | dict[str, Any] | PolicyConfig | None) -> PolicyConfig:
    if policy is None:
        return PolicyConfig.model_validate(BASE_PROFILES["default"])
    if isinstance(policy, PolicyConfig):
        return policy
    if isinstance(policy, str):
        if policy not in BASE_PROFILES:
            raise ValueError(f"unknown profile '{policy}' (available: {list(BASE_PROFILES)})")
        return PolicyConfig.model_validate(BASE_PROFILES[policy])
    if isinstance(policy, dict):
        return PolicyConfig.model_validate(policy)
    raise ValueError("policy must be a profile name, policy object, or null")


def resolve_policy(
    policy: str | dict[str, Any] | PolicyConfig | None = None,
    override: dict[str, Any] | PolicyOverride | None = None,
) -> ResolvedPolicy:
    """Deep-merge an optional sparse override onto a base profile or inline policy."""
    base = _coerce_base_policy(policy)
    ov = (
        override
        if isinstance(override, PolicyOverride)
        else (PolicyOverride.model_validate(override) if override else None)
    )

    # Start with canonical defaults so partial inline matrices always have all 4x2 cells.
    matrix = {cat: dict(stages) for cat, stages in BASE_PROFILES["default"]["matrix"].items()}
    for cat, stages in base.matrix.items():
        if cat not in POLICY_CATEGORIES:
            raise ValueError(f"invalid category '{cat}'")
        for st, act in stages.items():
            if st not in ("input", "output"):
                raise ValueError(f"invalid stage '{st}'")
            matrix.setdefault(cat, {})[st] = act

    inj_thr = float(base.thresholds.prompt_injection)
    unsafe_thr = float(base.thresholds.harmful)
    packs = list(base.detector_packs)
    disabled_det = set(base.disabled_detectors)
    failure_mode = base.failure_mode

    rules_by_key: dict[str, CustomRuleConfig] = {r.rule_key: r.model_copy(deep=True) for r in base.custom_rules}
    allows_by_id: dict[str, AllowlistConfig] = {a.id: a.model_copy(deep=True) for a in base.allowlists}
    topics_by_key: dict[str, SemanticTopicConfig] = {t.topic_key: t.model_copy(deep=True) for t in base.semantic_topics}

    if ov is not None:
        if ov.matrix:
            for cat, stages in ov.matrix.items():
                if cat not in POLICY_CATEGORIES:
                    raise ValueError(f"invalid override category '{cat}'")
                for st, act in stages.items():
                    if st not in ("input", "output"):
                        raise ValueError(f"invalid override stage '{st}'")
                    matrix.setdefault(cat, {})[st] = act
        if ov.thresholds:
            for key in ov.thresholds:
                if key not in THRESHOLD_KEYS:
                    raise ValueError(f"unknown threshold key '{key}' (allowed: {sorted(THRESHOLD_KEYS)})")
            if "prompt_injection" in ov.thresholds:
                val = float(ov.thresholds["prompt_injection"])
                if not (0.0 <= val <= 1.0):
                    raise ValueError("thresholds.prompt_injection must be between 0 and 1")
                inj_thr = val
            if "harmful" in ov.thresholds:
                val = float(ov.thresholds["harmful"])
                if not (0.0 <= val <= 1.0):
                    raise ValueError("thresholds.harmful must be between 0 and 1")
                unsafe_thr = val
        if ov.detector_packs is not None:
            _validate_detector_packs(ov.detector_packs)
            packs = list(ov.detector_packs)
        if ov.disabled_detectors is not None:
            _validate_disabled_detectors(ov.disabled_detectors)
            disabled_det = set(ov.disabled_detectors)
        if ov.failure_mode is not None:
            failure_mode = ov.failure_mode
        if ov.custom_rules:
            for r in ov.custom_rules:
                rules_by_key[r.rule_key] = r.model_copy(deep=True)
        if ov.rule_overrides:
            for key, rov in ov.rule_overrides.items():
                if key in rules_by_key:
                    cur = rules_by_key[key]
                    rules_by_key[key] = cur.model_copy(
                        update={
                            **({"enabled": rov.enabled} if rov.enabled is not None else {}),
                            **({"action": rov.action} if rov.action is not None else {}),
                        }
                    )
        if ov.allowlists:
            for a in ov.allowlists:
                allows_by_id[a.id] = a.model_copy(deep=True)
        if ov.allowlist_disabled:
            disabled_allow = set(ov.allowlist_disabled)
            for aid, cur in list(allows_by_id.items()):
                if aid in disabled_allow:
                    allows_by_id[aid] = cur.model_copy(update={"enabled": False})
        if ov.semantic_topics:
            for t in ov.semantic_topics:
                topics_by_key[t.topic_key] = t.model_copy(deep=True)
        if ov.topic_overrides:
            for key, tov in ov.topic_overrides.items():
                if key in topics_by_key:
                    cur = topics_by_key[key]
                    topics_by_key[key] = cur.model_copy(
                        update={
                            **({"enabled": tov.enabled} if tov.enabled is not None else {}),
                            **({"action": tov.action} if tov.action is not None else {}),
                            **({"threshold": tov.threshold} if tov.threshold is not None else {}),
                        }
                    )

    active_rules = list(rules_by_key.values())
    active_allows = list(allows_by_id.values())
    active_topics = list(topics_by_key.values())

    if len(active_rules) > MAX_CUSTOM_RULES:
        raise ValueError(f"maximum {MAX_CUSTOM_RULES} custom rules allowed")
    if len(active_allows) > MAX_ALLOWLISTS:
        raise ValueError(f"maximum {MAX_ALLOWLISTS} allowlist entries allowed")
    if len(active_topics) > MAX_TOTAL_TOPICS:
        raise ValueError(f"maximum {MAX_TOTAL_TOPICS} semantic topics allowed")
    if sum(1 for t in active_topics if t.enabled) > MAX_ENABLED_TOPICS:
        raise ValueError(f"maximum {MAX_ENABLED_TOPICS} enabled semantic topics allowed")

    compiled_hash = compute_policy_hash(active_rules, active_allows)
    policy_hash = compute_effective_policy_hash(
        matrix=matrix,
        inj_threshold=inj_thr,
        unsafe_threshold=unsafe_thr,
        detector_packs=set(packs),
        disabled_detectors=disabled_det,
        failure_mode=failure_mode,
        custom_rules=active_rules,
        allowlists=active_allows,
        semantic_topics=active_topics,
    )
    return ResolvedPolicy(
        matrix=matrix,
        inj_threshold=inj_thr,
        unsafe_threshold=unsafe_thr,
        detector_packs=set(packs),
        disabled_detectors=disabled_det,
        failure_mode=failure_mode,
        custom_rules=active_rules,
        allowlists=active_allows,
        semantic_topics=active_topics,
        policy_hash=policy_hash,
        compiled_hash=compiled_hash,
    )


def compute_policy_hash(
    custom_rules: list[CustomRuleConfig],
    allowlists: list[AllowlistConfig],
) -> str:
    """Compute a stable SHA-256 cache key over enabled compilable rules and allowlists."""
    canonical = {
        "rules": [
            r.model_dump()
            for r in sorted(custom_rules, key=lambda x: x.rule_key)
            if r.enabled
        ],
        "allowlists": [
            a.model_dump()
            for a in sorted(allowlists, key=lambda x: x.id)
            if a.enabled
        ],
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def compute_effective_policy_hash(
    *,
    matrix: dict[str, dict[str, str]],
    inj_threshold: float,
    unsafe_threshold: float,
    detector_packs: set[str],
    disabled_detectors: set[str],
    failure_mode: str,
    custom_rules: list[CustomRuleConfig],
    allowlists: list[AllowlistConfig],
    semantic_topics: list[SemanticTopicConfig],
) -> str:
    """Compute a stable SHA-256 hash over the entire effective policy."""
    canonical = {
        "matrix": matrix,
        "thresholds": {
            "prompt_injection": inj_threshold,
            "harmful": unsafe_threshold,
        },
        "detector_packs": sorted(detector_packs),
        "disabled_detectors": sorted(disabled_detectors),
        "failure_mode": failure_mode,
        "rules": [
            r.model_dump()
            for r in sorted(custom_rules, key=lambda x: x.rule_key)
            if r.enabled
        ],
        "allowlists": [
            a.model_dump()
            for a in sorted(allowlists, key=lambda x: x.id)
            if a.enabled
        ],
        "semantic_topics": [
            t.model_dump()
            for t in sorted(semantic_topics, key=lambda x: x.topic_key)
            if t.enabled
        ],
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


@dataclass
class CompiledPatternRule:
    rule_key: str
    category: str
    stage: str
    action: str
    compiled: re2.Regexp


@dataclass
class CompiledAllowlist:
    allowlist_id: str
    category: str
    kind: str
    exact_lower: str | None = None
    compiled: re2.Regexp | None = None


@dataclass
class CompiledPolicy:
    policy_hash: str
    kw_automaton: ahocorasick.Automaton | None
    pattern_rules: list[CompiledPatternRule] = field(default_factory=list)
    allowlists: list[CompiledAllowlist] = field(default_factory=list)


def compile_policy(resolved: ResolvedPolicy) -> CompiledPolicy:
    by_word: dict[str, list[tuple[str, str, str, str, int]]] = {}
    pattern_rules: list[CompiledPatternRule] = []
    for rule in resolved.custom_rules:
        if not rule.enabled:
            continue
        if rule.kind == "keyword":
            for phrase in rule.keywords or []:
                key = phrase.lower()
                if not key:
                    continue
                by_word.setdefault(key, []).append(
                    (rule.rule_key, rule.category, rule.stage, rule.action, len(key))
                )
        elif rule.kind == "pattern":
            compiled = validate_pattern(rule.pattern or "")
            pattern_rules.append(
                CompiledPatternRule(
                    rule_key=rule.rule_key,
                    category=rule.category,
                    stage=rule.stage,
                    action=rule.action,
                    compiled=compiled,
                )
            )
    kw_automaton: ahocorasick.Automaton | None = None
    if by_word:
        kw_automaton = ahocorasick.Automaton()
        for key, entries in by_word.items():
            kw_automaton.add_word(key, entries)
        kw_automaton.make_automaton()

    allowlists: list[CompiledAllowlist] = []
    for entry in resolved.allowlists:
        if not entry.enabled:
            continue
        if entry.kind == "exact":
            allowlists.append(
                CompiledAllowlist(
                    allowlist_id=entry.id,
                    category=entry.category,
                    kind="exact",
                    exact_lower=entry.value.strip().lower(),
                )
            )
        else:
            compiled = validate_pattern(entry.value)
            allowlists.append(
                CompiledAllowlist(
                    allowlist_id=entry.id,
                    category=entry.category,
                    kind="pattern",
                    compiled=compiled,
                )
            )
    return CompiledPolicy(
        policy_hash=resolved.compiled_hash,
        kw_automaton=kw_automaton,
        pattern_rules=pattern_rules,
        allowlists=allowlists,
    )


class CompiledPolicyCache:
    """Thread-safe LRU cache avoiding per-request RE2 and Aho-Corasick recompilation."""

    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = max(1, maxsize)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, CompiledPolicy] = OrderedDict()

    def get_or_compile(self, resolved: ResolvedPolicy) -> tuple[CompiledPolicy, bool]:
        key = resolved.compiled_hash
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached, True
        compiled = compile_policy(resolved)
        with self._lock:
            self._entries[key] = compiled
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)
        return compiled, False

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
