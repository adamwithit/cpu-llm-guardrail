"""Linear-time safe regex validation rejecting backtracking syntax."""

from __future__ import annotations

from functools import lru_cache

import re2


def _parse_brace_quantifier(pattern: str, idx: int) -> tuple[bool, int] | None:
    """Parse a {m}, {m,}, or {m,n} quantifier starting at idx.

    Returns (is_repeating, next_idx) if valid, or None if '{' is a literal.
    Only variable-length repeating forms ({m,} or {m,n} with n > 1) are treated
    as repeating so fixed-width repetitions like (\\d{3})+ remain allowed.
    """
    n = len(pattern)
    j = idx + 1
    while j < n and pattern[j].isdigit():
        j += 1
    if j == idx + 1 or j >= n:
        return None
    if pattern[j] == "}":
        return False, j + 1
    if pattern[j] != ",":
        return None
    j += 1
    k = j
    while k < n and pattern[k].isdigit():
        k += 1
    if k >= n or pattern[k] != "}":
        return None
    if k == j:
        # Unbounded {m,}
        return True, k + 1
    upper = int(pattern[j:k])
    return upper > 1, k + 1


def _consume_following_quantifier(pattern: str, idx: int) -> tuple[bool, int]:
    """Check whether a quantifier immediately follows idx.

    Returns (is_repeating, next_idx). Non-repeating quantifiers (?, {0,1}, {1})
    return is_repeating=False.
    """
    n = len(pattern)
    if idx >= n:
        return False, idx
    ch = pattern[idx]
    if ch in ("+", "*"):
        return True, idx + 1
    if ch == "?":
        return False, idx + 1
    if ch == "{":
        parsed = _parse_brace_quantifier(pattern, idx)
        if parsed is not None:
            return parsed
    return False, idx


def _check_unsafe_regex(pattern: str) -> None:
    """Single-pass structural validator rejecting backreferences, lookarounds, and nested quantifiers."""
    n = len(pattern)
    i = 0
    in_char_class = False
    char_class_start = False
    group_has_quant: list[bool] = []

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = pattern[i + 1]
            if not in_char_class and "1" <= nxt <= "9":
                raise ValueError(
                    "pattern uses unsupported backtracking feature (backreference or lookaround)"
                )
            i += 2
            continue

        if in_char_class:
            if ch == "]" and not char_class_start:
                in_char_class = False
            elif char_class_start and ch == "^":
                # Keep char_class_start True so a ']' right after '[^' is literal.
                i += 1
                continue
            char_class_start = False
            i += 1
            continue

        if ch == "[":
            in_char_class = True
            char_class_start = True
            i += 1
            continue

        if ch == "(":
            if i + 1 < n and pattern[i + 1] == "?":
                if pattern[i + 2 : i + 3] in ("=", "!") or pattern[i + 2 : i + 4] in ("<=", "<!"):
                    raise ValueError(
                        "pattern uses unsupported backtracking feature (backreference or lookaround)"
                    )
            group_has_quant.append(False)
            i += 1
            continue

        if ch == ")":
            had_quant = group_has_quant.pop() if group_has_quant else False
            is_repeating, next_i = _consume_following_quantifier(pattern, i + 1)
            if had_quant and is_repeating:
                raise ValueError("pattern contains unsafe nested quantifier (ReDoS risk)")
            if (had_quant or is_repeating) and group_has_quant:
                group_has_quant[-1] = True
            i = next_i if next_i > i + 1 else i + 1
            continue

        if ch in ("+", "*"):
            if group_has_quant:
                group_has_quant[-1] = True
            i += 1
            continue

        if ch == "{":
            parsed = _parse_brace_quantifier(pattern, i)
            if parsed is not None:
                is_repeating, next_i = parsed
                if is_repeating and group_has_quant:
                    group_has_quant[-1] = True
                i = next_i
                continue

        i += 1


@lru_cache(maxsize=1024)
def _compile_validated_pattern(pattern: str) -> re2.Regexp:
    _check_unsafe_regex(pattern)
    try:
        return re2.compile(pattern)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid linear-time regex pattern: {exc}") from exc


def validate_pattern(pattern: str) -> re2.Regexp:
    """Reject backreferences, lookarounds, and nested quantifiers before RE2 compile (LRU cached)."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("pattern must be a non-empty string")
    return _compile_validated_pattern(pattern)
