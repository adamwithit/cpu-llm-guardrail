"""Single-pass request normalization, trust-zone extraction, and CJK-aware token estimation."""

from __future__ import annotations

import base64
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import re2

INVISIBLE_CHARS = re2.compile(
    "[\u00ad\u034f\u115f\u1160\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2069"
    "\u3164\ufe00-\ufe0f\ufeff\uffa0\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)
BASE64_BLOB = re2.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


@dataclass
class NormalizedInput:
    system_text: str
    user_turn: str
    background_docs: str
    decoded_snippets: list[str] = field(default_factory=list)
    decoded_count: int = 0
    estimated_tokens: int = 0
    prior_user_turns: str = ""
    preextracted_windows: list[str] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Estimate tokens weighting CJK characters higher than ASCII via UTF-8 byte delta."""
    if not text:
        return 0
    char_len = len(text)
    utf8_len = len(text.encode("utf-8"))
    non_ascii_cjk = max((utf8_len - char_len) // 2, 0)
    other = max(char_len - non_ascii_cjk, 0)
    return max(int(non_ascii_cjk * 1.1 + other / 4.0), 1)


def _clean_text(text: str) -> str:
    return INVISIBLE_CHARS.sub("", unicodedata.normalize("NFKC", text))


def _should_skip_b64_candidate(blob: str) -> bool:
    if len(blob) > 2048 or len(blob) % 4 == 1:
        return True
    has_std = "+" in blob or "/" in blob
    has_url = "-" in blob or "_" in blob
    if has_std and has_url:
        return True
    if all(ch in _HEX_CHARS for ch in blob):
        return True
    has_upper = any("A" <= ch <= "Z" for ch in blob)
    has_digit = any("0" <= ch <= "9" for ch in blob)
    if not has_upper and not has_digit and "=" not in blob:
        return True
    if len(blob) % 4 != 0 and blob.isascii() and blob.isalpha():
        return True
    return False


def normalize_text(
    text: str,
    max_b64_decode: int = 8,
    max_b64_attempts: int = 64,
) -> tuple[str, list[str]]:
    """Apply NFKC, strip invisible characters, and return bounded printable Base64 decodes separately."""
    if not text:
        return "", []
    cleaned = _clean_text(text)
    decoded: list[str] = []
    attempts = 0
    for match in BASE64_BLOB.finditer(cleaned):
        if len(decoded) >= max_b64_decode or attempts >= max_b64_attempts:
            break
        blob = match.group(0)
        if _should_skip_b64_candidate(blob):
            continue
        attempts += 1
        padded = blob + "=" * ((4 - len(blob) % 4) % 4)
        is_urlsafe = "-" in blob or "_" in blob
        try:
            raw_bytes = (
                base64.urlsafe_b64decode(padded)
                if is_urlsafe
                else base64.b64decode(padded, validate=True)
            )
            if len(raw_bytes) < 9:
                continue
            txt = raw_bytes.decode("utf-8")
        except Exception:  # noqa: BLE001
            continue
        # Strip invisible chars before checking printable ratio so zero-width
        # obfuscation inside Base64 payloads is normalized instead of skipped.
        norm_txt = _clean_text(txt)
        if not norm_txt:
            continue
        printable = sum(1 for ch in norm_txt if ch.isprintable() or ch in "\n\r\t")
        if printable / len(norm_txt) >= 0.90:
            decoded.append(norm_txt)
    if decoded:
        cleaned = f"{cleaned}\n" + "\n".join(decoded)
    return cleaned, decoded


def _content_parts(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for part in value:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                out.append(part["text"])
        return out
    return []


def _extract_message_text(msg: dict[str, Any]) -> str:
    """Extract text from message content, refusal, reasoning, and tool/function calls."""
    chunks: list[str] = []
    chunks.extend(_content_parts(msg.get("content")))
    for key in ("refusal", "reasoning_content"):
        val = msg.get(key)
        if isinstance(val, str) and val:
            chunks.append(val)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if isinstance(fn, dict):
                name = fn.get("name")
                args = fn.get("arguments")
                if isinstance(name, str) and name:
                    chunks.append(name)
                if isinstance(args, str) and args:
                    chunks.append(args)
    legacy_fn = msg.get("function_call")
    if isinstance(legacy_fn, dict):
        name = legacy_fn.get("name")
        args = legacy_fn.get("arguments")
        if isinstance(name, str) and name:
            chunks.append(name)
        if isinstance(args, str) and args:
            chunks.append(args)
    return "\n".join(c for c in chunks if c)


def extract_output(payload: dict[str, Any] | str) -> str:
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, dict):
        return ""
    if isinstance(payload.get("text"), str) and "choices" not in payload:
        return payload["text"]
    chunks: list[str] = []
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        for key in ("message", "delta"):
            message = choice.get(key)
            if isinstance(message, dict):
                txt = _extract_message_text(message)
                if txt:
                    chunks.append(txt)
        chunks.extend(_content_parts(choice.get("text")))
    return "\n".join(chunks)


def extract_input(content: dict[str, Any] | str, content_format: str = "auto") -> NormalizedInput:
    """Extract and normalize text from raw text or OpenAI/rerank request shapes."""
    if isinstance(content, str):
        user_norm, decoded = normalize_text(content)
        return NormalizedInput(
            system_text="",
            user_turn=user_norm,
            background_docs="",
            decoded_snippets=decoded,
            decoded_count=len(decoded),
            estimated_tokens=estimate_tokens(content),
        )

    if not isinstance(content, dict):
        return NormalizedInput("", "", "", [], 0, 0)

    sys_parts: list[str] = []
    prior_user_parts: list[str] = []
    bg_parts: list[str] = []
    user_raw = ""
    preextracted_windows: list[str] = []
    extra_decoded: list[str] = []

    fmt = content_format
    if fmt == "auto":
        if "messages" in content:
            fmt = "openai_chat"
        elif "prompt" in content:
            fmt = "openai_completion"
        elif "input" in content:
            fmt = "openai_embeddings"
        elif "query" in content and "documents" in content:
            fmt = "rerank"
        elif (
            "user_turn" in content
            or "background_docs" in content
            or "system_text" in content
            or "prior_user_turns" in content
            or "background_windows" in content
        ):
            fmt = "zones"
        else:
            fmt = "raw"

    if fmt == "zones":
        if isinstance(content.get("system_text"), str) and content["system_text"]:
            sys_parts.append(content["system_text"])
        if isinstance(content.get("user_turn"), str):
            user_raw = content["user_turn"]
        if isinstance(content.get("prior_user_turns"), str) and content["prior_user_turns"]:
            prior_user_parts.append(content["prior_user_turns"])
        bg_val = content.get("background_docs")
        if isinstance(bg_val, str) and bg_val:
            bg_parts.append(bg_val)
        elif isinstance(bg_val, list):
            bg_parts.extend(_content_parts(bg_val))
        bw_val = content.get("background_windows")
        if isinstance(bw_val, list):
            for w in bw_val:
                if isinstance(w, str) and w:
                    preextracted_windows.append(_clean_text(w))
        ds_val = content.get("decoded_snippets")
        if isinstance(ds_val, list):
            for s in ds_val:
                if isinstance(s, str) and s:
                    extra_decoded.append(_clean_text(s))
    elif fmt == "openai_chat":
        messages = content.get("messages") or []
        last_user_idx = -1
        for i, msg in enumerate(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user_idx = i
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            text = _extract_message_text(msg)
            if not text:
                continue
            if role in ("system", "developer"):
                sys_parts.append(text)
            elif i == last_user_idx:
                user_raw = text
            elif role == "user":
                prior_user_parts.append(text)
            else:
                bg_parts.append(text)
    elif fmt == "openai_completion":
        user_raw = "\n".join(_content_parts(content.get("prompt")))
    elif fmt == "openai_embeddings":
        user_raw = "\n".join(_content_parts(content.get("input")))
    elif fmt == "rerank":
        user_raw = "\n".join(_content_parts(content.get("query")))
        for doc in content.get("documents") or []:
            if isinstance(doc, dict):
                bg_parts.extend(_content_parts(doc.get("text")))
            else:
                bg_parts.extend(_content_parts(doc))
    elif isinstance(content.get("text"), str):
        user_raw = content["text"]

    raw_joined = "\n".join([*sys_parts, *prior_user_parts, user_raw, *bg_parts])
    sys_norm, d0 = normalize_text("\n".join(sys_parts))
    prior_norm, d1 = normalize_text("\n\n".join(prior_user_parts))
    user_norm, d2 = normalize_text(user_raw)
    bg_norm, d3 = normalize_text("\n\n".join(bg_parts))
    all_decoded = [*d0, *d1, *d2, *d3, *extra_decoded]
    return NormalizedInput(
        system_text=sys_norm,
        user_turn=user_norm,
        background_docs=bg_norm,
        decoded_snippets=all_decoded,
        decoded_count=len(all_decoded),
        estimated_tokens=estimate_tokens(raw_joined),
        prior_user_turns=prior_norm,
        preextracted_windows=preextracted_windows,
    )
