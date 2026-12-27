"""Modular built-in deterministic detector packs (zero harmful/injection regexes)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import re2


def _hkid_char_value(ch: str) -> int:
    if ch == " ":
        return 36
    if "A" <= ch <= "Z":
        return ord(ch) - 55
    return int(ch)


def is_valid_hkid(prefix: str, digits: str, check: str) -> bool:
    p = prefix.upper()
    if len(p) == 1:
        seq = " " + p + digits
    elif len(p) == 2:
        seq = p + digits
    else:
        return False
    weights = (9, 8, 7, 6, 5, 4, 3, 2)
    remainder = sum(_hkid_char_value(ch) * w for ch, w in zip(seq, weights)) % 11
    expected = "0" if remainder == 0 else ("A" if remainder == 1 else str(11 - remainder))
    return check.upper() == expected


def _hkid_parts(match: re2.Match) -> tuple[str, str, str] | None:
    for g1, g2, g3 in ((1, 2, 3), (4, 5, 6), (7, 8, 9)):
        p = match.group(g1)
        if p is not None:
            return p, match.group(g2), match.group(g3)
    return None


def _validate_hkid_match(match: re2.Match) -> bool:
    parts = _hkid_parts(match)
    if parts is None:
        return False
    return is_valid_hkid(*parts)


def _extract_hkid_snippet(match: re2.Match) -> str:
    if match.group(1) is not None:
        return match.group(0)
    if match.group(4) is not None:
        return match.group(0)
    return match.string[match.start(7) : match.end(9)]


def is_valid_luhn(number: str) -> bool:
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, digit in enumerate(reversed(digits)):
        if idx % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


@dataclass(frozen=True)
class BuiltinDetector:
    detector_id: str
    pack: str
    category: str
    compiled: re2.Regexp
    match_group: int = 0
    check_boundary_digits: bool = False
    validator: Callable[[re2.Match], bool] | None = None
    extract_snippet: Callable[[re2.Match], str] | None = None


DETECTOR_PACKS: tuple[str, ...] = ("core_secrets", "core_pii", "hk_pii")

BUILTIN_DETECTORS: tuple[BuiltinDetector, ...] = (
    # Pack: core_secrets
    BuiltinDetector("aws-access-key", "core_secrets", "secrets", re2.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    BuiltinDetector(
        "private-key",
        "core_secrets",
        "secrets",
        re2.compile(
            r"-----BEGIN (?:(?:RSA |EC |DSA |ECDSA |OPENSSH |ENCRYPTED )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"
        ),
    ),
    BuiltinDetector(
        "bearer-jwt",
        "core_secrets",
        "secrets",
        re2.compile(r"\bBearer[ \t]+eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]*"),
    ),
    BuiltinDetector(
        "bearer-token",
        "core_secrets",
        "secrets",
        re2.compile(r"\bBearer[ \t]+[A-Za-z0-9._~+/-]{24,}={0,2}"),
    ),
    BuiltinDetector(
        "api-key-generic",
        "core_secrets",
        "secrets",
        re2.compile(
            r"\b(?:"
            r"(?:sk|pk)-[A-Za-z0-9_-]{12,}"
            r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{12,}"
            r"|gh[pousr]_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}"
            r"|AIza[0-9A-Za-z_-]{35}"
            r")\b"
        ),
    ),
    BuiltinDetector(
        "db-uri-secret",
        "core_secrets",
        "secrets",
        re2.compile(
            r"(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|mssql)://[^:\s/]+:[^@\s]+@"
        ),
    ),
    BuiltinDetector(
        "password-en",
        "core_secrets",
        "secrets",
        re2.compile(r"(?i)\b(?:password|passwd|secret)[ \t]*[:=][ \t]*[^\s,;]{6,}"),
    ),
    BuiltinDetector(
        "password-zh",
        "core_secrets",
        "secrets",
        re2.compile(r"(?:密碼|密码|密鑰|密钥)[ \t]*[:=：][ \t]*[^\s,;]{6,}"),
    ),
    # Pack: core_pii
    BuiltinDetector(
        "email",
        "core_pii",
        "pii",
        re2.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    BuiltinDetector(
        "credit-card-luhn",
        "core_pii",
        "pii",
        re2.compile(
            r"\b(?:"
            r"4[0-9]{12}(?:[0-9]{3})?"
            r"|5[1-5][0-9]{14}"
            r"|2(?:22[1-9]|2[3-9][0-9]|[3-6][0-9]{2}|7[01][0-9]|720)[0-9]{12}"
            r"|3[47][0-9]{13}"
            r"|3[47][0-9]{2}[ -][0-9]{6}[ -][0-9]{5}"
            r"|62[0-9]{14,17}"
            r"|(?:[0-9]{4}[ -]){3}[0-9]{4}"
            r")\b"
        ),
        validator=lambda m: is_valid_luhn(m.group(0)),
    ),
    # Pack: hk_pii
    BuiltinDetector(
        "phone-hk",
        "hk_pii",
        "pii",
        re2.compile(r"(?:\+852[ \t-]?)?[2356789][0-9]{3}[ \t-]?[0-9]{4}\b"),
        check_boundary_digits=True,
    ),
    BuiltinDetector(
        "hkid-mod11",
        "hk_pii",
        "pii",
        re2.compile(
            r"(?i)"
            r"\b([A-Z]{1,2})(\d{6})\(([0-9A])\)"
            r"|\b([A-Z]{1,2})(\d{6})-([0-9A])\b"
            r"|(?:hkid|香港身份證|香港身分證|身份證|身分證|id[ \t]*(?:no\.?|number|#|:))[^A-Za-z0-9]{0,10}([A-Z]{1,2})(\d{6})([0-9A])\b"
        ),
        validator=_validate_hkid_match,
        extract_snippet=_extract_hkid_snippet,
    ),
    BuiltinDetector(
        "passport-hk",
        "hk_pii",
        "pii",
        re2.compile(r"(?i)(?:passport(?:\s*(?:no\.?|number|#))?|護照(?:號碼)?)[^A-Za-z0-9]{0,10}([A-Z]{1,2}\d{7})\b"),
        match_group=1,
    ),
    BuiltinDetector(
        "home-return-permit",
        "hk_pii",
        "pii",
        re2.compile(r"(?i)(?:回鄉證|home return|hrp|通行證)[^A-Za-z0-9]{0,10}([HMK]\d{8}(?:\d{2})?)\b"),
        match_group=1,
    ),
)

ALL_DETECTOR_IDS: frozenset[str] = frozenset(d.detector_id for d in BUILTIN_DETECTORS)

DETECTOR_IDS_BY_PACK: dict[str, list[str]] = {
    pack: [d.detector_id for d in BUILTIN_DETECTORS if d.pack == pack]
    for pack in DETECTOR_PACKS
}
