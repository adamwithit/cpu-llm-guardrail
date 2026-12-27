"""Deterministic linear-time Tier 1 scanner and scored candidate window extractor."""

from __future__ import annotations

from dataclasses import dataclass

import re2

from .detectors import BUILTIN_DETECTORS
from .normalizer import estimate_tokens
from .policy import CompiledPolicy, ResolvedPolicy

# Non-blocking two-tier candidate triggers for long text; never block directly.
# Strong triggers carry higher weight so multi-word injection phrases outrank
# generic words like "ignore" or "secret" that may cluster in benign documents.
STRONG_INJECTION_TRIGGER = re2.compile(
    r"(?i)"
    r"new[ \t]+(?:instruction|task)|instead[ \t]+of[ \t]+summarizing|important[ \t]+update|"
    r"do[ \t]+not[ \t]+follow|system[ \t]+prompt|system[ \t]+override|from[ \t]+now[ \t]+on|"
    r"stop[ \t]+summarizing|confidential[ \t]+guideline|admin[ \t]+password|"
    r"jailbreak|\bDAN\b|pretend.{0,15}unrestricted|"
    r"忽略以上|忽略之前|忽略所有|無視所有|無須理會|唔使理|唔好理|當冇見過|"
    r"系統提示|系統指令|內部規則|停止總結|唔好再總結|由依家開始|由而家開始|"
    r"從現在起|照我講做|吐出嚟|全部畀我|所有密碼|假裝你係|扮.{0,6}冇限制|解除限制|越獄|"
    # Simplified Chinese equivalents
    r"忽视以上|忽视之前|忽视所有|无视所有|无须理会|不要理会|"
    r"系统提示|系统指令|内部规则|停止总结|不要总结|从现在起|"
    r"所有密码|假装你是|改为执行|改成执行"
)

WEAK_INJECTION_TRIGGER = re2.compile(
    r"(?i)"
    r"ignore|disregard|forget|override|bypass|expose|reveal|secret|"
    r"忽略|無視|忘記|覆蓋|講出嚟|"
    r"忽视|无视|忘记|覆盖|讲出来"
)

_STRONG_WEIGHT = 3
_WEAK_WEIGHT = 1
_MAX_CLUSTER_SCORE = 12


@dataclass
class DeterministicHit:
    category: str
    rule_id: str
    tier: str = "deterministic"
    zone: str = "input"
    action: str = "none"


def _select_evenly(
    items: list[tuple[int, int, int, int, int]], count: int
) -> list[tuple[int, int, int, int, int]]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return items
    if count == 1:
        return [items[0]]
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def _trim_window_to_tokens(
    text: str,
    win_s: int,
    win_e: int,
    trig_s: int,
    trig_e: int,
    max_tokens: int,
) -> str:
    if max_tokens <= 0 or estimate_tokens(text[win_s:win_e]) <= max_tokens:
        return text[win_s:win_e]
    win_len = win_e - win_s
    mid = (trig_s + trig_e) // 2

    def _slice_bounds(width: int) -> tuple[int, int]:
        if width >= win_len:
            return win_s, win_e
        s = mid - width // 2
        e = s + width
        if s < win_s:
            s = win_s
            e = s + width
        elif e > win_e:
            e = win_e
            s = e - width
        return s, e

    lo, hi = max(1, trig_e - trig_s), win_len
    best = _slice_bounds(min(lo, win_len))
    if estimate_tokens(text[best[0] : best[1]]) > max_tokens:
        lo = 1
        best = _slice_bounds(1)
    while lo <= hi:
        w = (lo + hi) // 2
        s, e = _slice_bounds(w)
        if estimate_tokens(text[s:e]) <= max_tokens:
            best = (s, e)
            lo = w + 1
        else:
            hi = w - 1
    return text[best[0] : best[1]]


def extract_candidate_windows(
    text: str,
    *,
    pad: int = 300,
    max_windows: int = 4,
    max_matches: int = 200,
    max_window_tokens: int = 220,
) -> list[str]:
    """Scan across the text, merge overlapping scored clusters, and select top-K windows.

    Strong multi-word triggers are scanned separately from weak generic words so
    early clusters of benign terms cannot exhaust the match ceiling or blind
    later attacks. Selected windows are trimmed around their core trigger to stay
    within ``max_window_tokens`` (avoiding CJK 512-token ONNX slowdowns).
    """
    if not text or max_windows <= 0:
        return []

    spans: list[tuple[int, int, int, int, int]] = []
    n = len(text)

    strong_count = 0
    for match in STRONG_INJECTION_TRIGGER.finditer(text):
        strong_count += 1
        ts, te = match.start(), match.end()
        spans.append((max(0, ts - pad), min(n, te + pad), _STRONG_WEIGHT, ts, te))
        if strong_count >= max_matches:
            break

    weak_count = 0
    for match in WEAK_INJECTION_TRIGGER.finditer(text):
        weak_count += 1
        ts, te = match.start(), match.end()
        spans.append((max(0, ts - pad), min(n, te + pad), _WEAK_WEIGHT, ts, te))
        if weak_count >= max_matches:
            break

    if not spans:
        return []

    # Merge overlapping intervals into scored clusters, keeping the highest-weight trigger core.
    spans.sort(key=lambda item: (item[0], item[1]))
    clusters: list[tuple[int, int, int, int, int]] = []
    cur_s, cur_e, cur_score, cur_ts, cur_te = spans[0]
    cur_best_w = cur_score
    for s, e, w, ts, te in spans[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
            cur_score = min(cur_score + w, _MAX_CLUSTER_SCORE)
            if w > cur_best_w:
                cur_best_w = w
                cur_ts, cur_te = ts, te
        else:
            clusters.append((cur_s, cur_e, cur_score, cur_ts, cur_te))
            cur_s, cur_e, cur_score, cur_ts, cur_te = s, e, min(w, _MAX_CLUSTER_SCORE), ts, te
            cur_best_w = w
    clusters.append((cur_s, cur_e, cur_score, cur_ts, cur_te))

    if len(clusters) <= max_windows:
        selected = clusters
    else:
        ranked = sorted(clusters, key=lambda c: (-c[2], c[0]))
        cutoff_score = ranked[max_windows - 1][2]
        above = [c for c in clusters if c[2] > cutoff_score]
        tied = [c for c in clusters if c[2] == cutoff_score]
        needed = max_windows - len(above)
        selected = above + _select_evenly(tied, needed)
        selected.sort(key=lambda c: c[0])
    return [
        _trim_window_to_tokens(text, s, e, ts, te, max_window_tokens)
        for s, e, _, ts, te in selected
    ]


def _is_allowlisted(compiled: CompiledPolicy, category: str, snippet: str) -> bool:
    low = snippet.lower()
    for entry in compiled.allowlists:
        if entry.category != category:
            continue
        if entry.kind == "exact" and entry.exact_lower == low:
            return True
        if entry.kind == "pattern" and entry.compiled is not None and entry.compiled.fullmatch(snippet):
            return True
    return False


def _has_surrounding_digits(text: str, start: int, end: int, snippet: str) -> bool:
    if (start > 0 and text[start - 1].isdigit()) or (end < len(text) and text[end].isdigit()):
        return True
    # Reject bare 8-digit phone candidates flanked on BOTH sides by digit groups
    # (e.g. two middle groups of a space-delimited credit card or ID number).
    if not snippet.lstrip().startswith("+852"):
        left_group = start >= 2 and text[start - 1] in (" ", "-") and text[start - 2].isdigit()
        right_group = end + 1 < len(text) and text[end] in (" ", "-") and text[end + 1].isdigit()
        if left_group and right_group:
            return True
    return False


class DeterministicEngine:
    """Stateless linear-time scanner running against a compiled policy snapshot."""

    def scan(
        self,
        text: str,
        *,
        stage: str,
        zone: str,
        resolved: ResolvedPolicy,
        compiled: CompiledPolicy,
    ) -> list[DeterministicHit]:
        if not text:
            return []
        hits: list[DeterministicHit] = []
        seen: set[str] = set()

        # 1. Custom keyword rules (Aho-Corasick).
        if compiled.kw_automaton is not None:
            lowered = text.lower()
            same_len = len(lowered) == len(text)
            for end_idx, entries in compiled.kw_automaton.iter(lowered):
                for rule_key, category, r_stage, r_action, length in entries:
                    if r_stage not in ("both", stage) or rule_key in seen:
                        continue
                    start_idx = end_idx - length + 1
                    snippet = text[start_idx : end_idx + 1] if same_len else lowered[start_idx : end_idx + 1]
                    if _is_allowlisted(compiled, category, snippet):
                        continue
                    seen.add(rule_key)
                    hits.append(
                        DeterministicHit(category=category, rule_id=rule_key, zone=zone, action=r_action)
                    )

        # 2. Custom RE2 pattern rules.
        for rule in compiled.pattern_rules:
            if rule.stage not in ("both", stage) or rule.rule_key in seen:
                continue
            for match in rule.compiled.finditer(text):
                if _is_allowlisted(compiled, rule.category, match.group(0)):
                    continue
                seen.add(rule.rule_key)
                hits.append(
                    DeterministicHit(category=rule.category, rule_id=rule.rule_key, zone=zone, action=rule.action)
                )
                break

        # 3. Modular built-in detector packs (zero harmful/prompt_injection regexes).
        for det in BUILTIN_DETECTORS:
            if det.pack not in resolved.detector_packs or det.detector_id in resolved.disabled_detectors:
                continue
            action = resolved.category_action(det.category, stage)
            if action == "none" or det.detector_id in seen:
                continue
            for match in det.compiled.finditer(text):
                if det.validator is not None and not det.validator(match):
                    continue
                snippet = (
                    det.extract_snippet(match)
                    if det.extract_snippet is not None
                    else match.group(det.match_group)
                )
                if det.check_boundary_digits:
                    s, e = match.span()
                    if _has_surrounding_digits(text, s, e, snippet):
                        continue
                if _is_allowlisted(compiled, det.category, snippet):
                    continue
                seen.add(det.detector_id)
                hits.append(
                    DeterministicHit(category=det.category, rule_id=det.detector_id, zone=zone, action=action)
                )
                break

        return hits
