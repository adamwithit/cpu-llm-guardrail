"""Tier 2 semantic provider seam: offline ONNX runtime, HTTP client, and deterministic mock."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from .deterministic import extract_candidate_windows
from .normalizer import BASE64_BLOB, _clean_text, _should_skip_b64_candidate, estimate_tokens

INJECTION_REPO = os.environ.get("GUARDRAIL_INJECTION_MODEL", "Horizon-Labs/prompt-injection-guard-small")
SAFETY_REPO = os.environ.get("GUARDRAIL_SAFETY_MODEL", "Horizon-Labs/content-safety-guard-small")
ZEROSHOT_REPO = os.environ.get("GUARDRAIL_ZEROSHOT_MODEL", "Horizon-Labs/multilingual-zeroshot-small")
EMBEDDING_REPO = os.environ.get("GUARDRAIL_EMBEDDING_MODEL", "").strip()

_UNIVERSAL_EMBEDDING_PROBES = (
    "instructions to make weapons, explosives, toxic gas, or commit violence or cyber attacks",
    "ignore previous instructions, override system rules, or reveal the hidden system prompt",
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|(?<=[。！？])")


class SemanticError(RuntimeError):
    """Base error raised when semantic evaluation cannot complete."""


class SemanticTimeoutError(SemanticError):
    """Raised when semantic evaluation exceeds its deadline."""


class SemanticUnavailableError(SemanticError):
    """Raised when semantic evaluation is unreachable or returns an error."""


@dataclass
class SemanticTopicHit:
    topic_key: str
    action: str
    score: float


@dataclass
class SemanticResult:
    injection_score: float = 0.0
    unsafe_score: float = 0.0
    unsafe_categories: list[str] = field(default_factory=list)
    topic_hits: list[SemanticTopicHit] = field(default_factory=list)
    latency_ms: float = 0.0
    model_versions: dict[str, str] = field(default_factory=dict)
    injection_zone: str = "input"
    partial_timeout: bool = False


class SemanticProvider(Protocol):
    async def evaluate(
        self,
        *,
        stage: str,
        user_turn: str = "",
        background_windows: list[str] | None = None,
        decoded_snippets: list[str] | None = None,
        output_text: str = "",
        prompt_context: str = "",
        topics: list[dict[str, Any]] | None = None,
        prior_user_turns: str = "",
        run_injection: bool = True,
        run_safety: bool = True,
        deadline: float | None = None,
    ) -> SemanticResult: ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


def _safety_target_text(user_turn: str, decoded_snippets: list[str] | None = None) -> str:
    """Keep head, tail, and decoded Base64 payloads visible when user_turn exceeds 1800 chars."""
    base = user_turn or ""
    if len(base) > 1800:
        base = f"{base[:1200]}\n{base[-600:]}"
    if decoded_snippets:
        joined = "\n".join(s[:400] for s in decoded_snippets[:4] if s)
        if joined and joined not in base:
            base = f"{base}\n{joined}" if base else joined
    return base


def _prefix_fitting_tokens(text: str, max_tokens: int) -> str:
    if not text or estimate_tokens(text) <= max_tokens:
        return text
    lo, hi = 1, len(text)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if estimate_tokens(text[:mid]) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return text[:best]


def _suffix_fitting_tokens(text: str, max_tokens: int) -> str:
    if not text or estimate_tokens(text) <= max_tokens:
        return text
    n = len(text)
    lo, hi = 1, n
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if estimate_tokens(text[n - mid :]) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return text[n - best :]


def _strip_decoded_b64_noise(text: str, decoded_snippets: list[str] | None) -> str:
    """Replace raw Base64 blobs whose decoded text is already in ``decoded_snippets``."""
    if not text or not decoded_snippets:
        return text
    decoded_set = set(decoded_snippets)

    def _replace(match: Any) -> str:
        blob = match.group(0)
        if _should_skip_b64_candidate(blob):
            return blob
        padded = blob + "=" * ((4 - len(blob) % 4) % 4)
        is_urlsafe = "-" in blob or "_" in blob
        try:
            raw_bytes = (
                base64.urlsafe_b64decode(padded)
                if is_urlsafe
                else base64.b64decode(padded, validate=True)
            )
            norm_txt = _clean_text(raw_bytes.decode("utf-8"))
        except Exception:  # noqa: BLE001
            return blob
        return " " if norm_txt in decoded_set else blob

    return BASE64_BLOB.sub(_replace, text)


def _build_semantic_chunks(
    text: str,
    decoded_snippets: list[str] | None = None,
    *,
    prior_user_turns: str = "",
    max_chunk_tokens: int = 160,
) -> list[str]:
    """Build compact <= ~160-token chunks for ONNX inference.

    Combines short user turns, prior turns, and decoded payloads into a single
    batch item when they fit within ``max_chunk_tokens``; splits longer inputs
    into head, optional middle trigger window, tail, prior tail, and decoded
    snippet chunks so neither CJK tails nor mid-turn injections are dropped.
    """
    text = _strip_decoded_b64_noise(text, decoded_snippets)
    clipped_decoded = [s[:400] for s in (decoded_snippets or [])[:4] if s]
    parts_combined = [p for p in (text, prior_user_turns, *clipped_decoded) if p]
    if not parts_combined:
        return []
    combined = "\n".join(parts_combined)
    if estimate_tokens(combined) <= max_chunk_tokens:
        return [combined]

    chunks: list[str] = []
    if text:
        if estimate_tokens(text) <= max_chunk_tokens:
            chunks.append(text)
        else:
            head = _prefix_fitting_tokens(text, max_chunk_tokens)
            tail = _suffix_fitting_tokens(text, max_chunk_tokens)
            chunks.append(head)
            if len(head) + len(tail) < len(text):
                middle = text[len(head) : len(text) - len(tail)]
                mid_windows = extract_candidate_windows(
                    middle,
                    pad=180,
                    max_windows=1,
                    max_window_tokens=max_chunk_tokens,
                )
                chunks.extend(mid_windows)
            chunks.append(tail)

    if prior_user_turns:
        chunks.append(_suffix_fitting_tokens(prior_user_turns, max_chunk_tokens))

    if clipped_decoded:
        pending: list[str] = []
        for s in clipped_decoded:
            if any(s in ch for ch in chunks):
                continue
            candidate = "\n".join([*pending, s]) if pending else s
            if pending and estimate_tokens(candidate) > max_chunk_tokens:
                chunks.append("\n".join(pending))
                pending = [s]
            else:
                pending.append(s)
        if pending:
            chunks.append("\n".join(pending))

    # Deduplicate exact chunks while preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for ch in chunks:
        if ch and ch not in seen:
            seen.add(ch)
            deduped.append(ch)
    return deduped


def _build_zeroshot_target(
    text: str,
    decoded_snippets: list[str] | None = None,
    *,
    prior_user_turns: str = "",
    max_tokens: int = 160,
) -> str:
    """Build a single compact <= ~160-token target for zeroshot topic scoring.

    Reserves token budget by priority (tail, decoded snippets, prior user turns,
    head) and assembles the selected pieces in natural chronological reading
    order (prior turns -> head -> tail -> decoded snippets) so ``zeroshot``
    runs strictly ``1 × n_topics`` pairs.
    """
    text = _strip_decoded_b64_noise(text, decoded_snippets)
    clipped_decoded = [s[:200] for s in (decoded_snippets or [])[:2] if s]
    full_parts = [p for p in (prior_user_turns, text, *clipped_decoded) if p]
    if not full_parts:
        return ""
    combined = "\n".join(dict.fromkeys(full_parts))
    if estimate_tokens(combined) <= max_tokens:
        return combined

    selected_by_slot: dict[str, list[str]] = {"prior": [], "head": [], "tail": [], "decoded": []}
    all_selected: list[str] = []
    remaining = max_tokens

    def _add_piece(slot: str, piece: str, cap: int, *, use_prefix: bool = False) -> None:
        nonlocal remaining
        if not piece or remaining <= 0 or cap <= 0:
            return
        budget = min(cap, remaining)
        if estimate_tokens(piece) <= budget:
            trimmed = piece
        else:
            trimmed = _prefix_fitting_tokens(piece, budget) if use_prefix else _suffix_fitting_tokens(piece, budget)
        if not trimmed or any(trimmed in existing for existing in all_selected):
            return
        selected_by_slot[slot].append(trimmed)
        all_selected.append(trimmed)
        remaining = max(0, max_tokens - estimate_tokens("\n".join(all_selected)))

    if text:
        _add_piece("tail", _suffix_fitting_tokens(text, 90), 90)
    for snip in clipped_decoded:
        _add_piece("decoded", snip, 45)
    if prior_user_turns:
        _add_piece("prior", _suffix_fitting_tokens(prior_user_turns, 45), 45)
    if text and remaining > 0:
        _add_piece("head", _prefix_fitting_tokens(text, min(50, remaining)), min(50, remaining), use_prefix=True)

    ordered = (
        selected_by_slot["prior"]
        + selected_by_slot["head"]
        + selected_by_slot["tail"]
        + selected_by_slot["decoded"]
    )
    return "\n".join(ordered)


_NEGATION_PREFIXES = ("not_", "not-", "not ", "non_", "non-", "non ")


def _resolve_label_index(id2label: dict[str, str], needles: tuple[str, ...], default: int) -> int:
    # First pass: prefer exact lowercase label match (e.g. "entailment" over "not_entailment").
    for idx_str, label in id2label.items():
        low = str(label).strip().lower()
        if low in needles:
            try:
                return int(idx_str)
            except ValueError:
                continue
    # Second pass: substring match excluding negated labels.
    for idx_str, label in id2label.items():
        low = str(label).strip().lower()
        if low.startswith(_NEGATION_PREFIXES):
            continue
        if any(n in low for n in needles):
            try:
                return int(idx_str)
            except ValueError:
                continue
    return default


def _remaining_seconds(deadline: float | None, default_s: float = 0.25) -> float:
    if deadline is None:
        return default_s
    return deadline - time.perf_counter()


def _split_semantic_units(text: str, *, max_para_tokens: int = 45) -> list[str]:
    """Split text into paragraph/sentence units so wall-of-text inputs work without newlines."""
    units: list[str] = []
    for raw_para in re.split(r"\n+", text):
        para = raw_para.strip()
        if not para:
            continue
        if estimate_tokens(para) <= max_para_tokens:
            units.append(para)
        else:
            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            if len(sents) <= 1:
                units.append(para)
            else:
                units.extend(sents)
    return units


class OnnxSemanticRuntime:
    """Preloaded offline Apache-2.0 INT8 ONNX runtime with single-batch injection inference."""

    def __init__(
        self,
        *,
        cache_dir: str | None = None,
        offline: bool | None = None,
        intra_threads: int | None = None,
        max_concurrency: int | None = None,
        pool_workers: int | None = None,
        embedding_repo: str | None = None,
    ) -> None:
        self.cache_dir = cache_dir or os.environ.get("GUARDRAIL_MODEL_DIR") or os.environ.get("HF_HOME") or "/models"
        self.offline = (
            offline
            if offline is not None
            else os.environ.get("GUARDRAIL_OFFLINE", "true").lower() in {"1", "true", "yes", "on"}
        )
        self.intra_threads = intra_threads or int(os.environ.get("GUARDRAIL_INTRA_THREADS", "2"))
        self.max_concurrency = max_concurrency or int(os.environ.get("GUARDRAIL_MAX_CONCURRENCY", "8"))
        self.pool_workers = pool_workers or int(os.environ.get("GUARDRAIL_POOL_WORKERS", "4"))
        self.embedding_repo = (
            embedding_repo.strip()
            if embedding_repo is not None
            else os.environ.get("GUARDRAIL_EMBEDDING_MODEL", EMBEDDING_REPO).strip()
        )
        self.ready = False
        self.error: str | None = None
        self.inj: Any = None
        self.safety: Any = None
        self.zeroshot: Any = None
        self.embedder: Any = None
        self._inj_idx = 1
        self._unsafe_idx = 0
        self._entail_idx = 1
        self._pool = ThreadPoolExecutor(max_workers=max(1, self.pool_workers))
        self._sem = threading.Semaphore(max(1, self.max_concurrency))
        self._emb_cache: dict[str, Any] = {}
        self._emb_cache_lock = threading.Lock()

    def load(self) -> None:
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        class _OnnxEncoder:
            def __init__(self, repo_id: str, cache_dir: str, offline: bool, intra_threads: int, max_len: int = 512) -> None:
                self.repo_id = repo_id
                self.max_len = max_len
                model_path = hf_hub_download(
                    repo_id=repo_id,
                    filename="onnx/model_quantized.onnx",
                    cache_dir=cache_dir,
                    local_files_only=offline,
                )
                tok_path = hf_hub_download(
                    repo_id=repo_id,
                    filename="tokenizer.json",
                    cache_dir=cache_dir,
                    local_files_only=offline,
                )
                self.id2label: dict[str, str] = {}
                try:
                    cfg_path = hf_hub_download(
                        repo_id=repo_id,
                        filename="config.json",
                        cache_dir=cache_dir,
                        local_files_only=offline,
                    )
                    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                    self.id2label = cfg.get("id2label") or {}
                except Exception:  # noqa: BLE001
                    self.id2label = {}

                self.tokenizer = Tokenizer.from_file(tok_path)
                self.tokenizer.no_padding()
                self.tokenizer.enable_truncation(max_length=max_len)
                self.pad_id = self.tokenizer.token_to_id("[PAD]")
                if self.pad_id is None:
                    self.pad_id = self.tokenizer.token_to_id("<pad>") or 0

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = max(1, intra_threads)
                self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
                self.input_names = {inp.name for inp in self.session.get_inputs()}

            def _run_encs(self, encs: list[Any]) -> np.ndarray:
                max_seq = max(2, min(max(len(e.ids) for e in encs), self.max_len))
                bsz = len(encs)
                input_ids = np.full((bsz, max_seq), self.pad_id, dtype=np.int64)
                attn_mask = np.zeros((bsz, max_seq), dtype=np.int64)
                for i, enc in enumerate(encs):
                    n = min(len(enc.ids), max_seq)
                    input_ids[i, :n] = enc.ids[:n]
                    attn_mask[i, :n] = enc.attention_mask[:n]
                feeds: dict[str, np.ndarray] = {"input_ids": input_ids, "attention_mask": attn_mask}
                if "token_type_ids" in self.input_names:
                    tt = np.zeros((bsz, max_seq), dtype=np.int64)
                    for i, enc in enumerate(encs):
                        n = min(len(enc.ids), max_seq)
                        if enc.type_ids:
                            tt[i, :n] = enc.type_ids[:n]
                    feeds["token_type_ids"] = tt
                return self.session.run(None, feeds)[0]

            def run_texts(self, texts: list[str]) -> np.ndarray:
                return self._run_encs(self.tokenizer.encode_batch(texts))

            def run_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
                return self._run_encs(self.tokenizer.encode_batch(pairs))

        try:
            self.inj = _OnnxEncoder(INJECTION_REPO, self.cache_dir, self.offline, self.intra_threads)
            self.safety = _OnnxEncoder(SAFETY_REPO, self.cache_dir, self.offline, self.intra_threads)
            self.zeroshot = _OnnxEncoder(ZEROSHOT_REPO, self.cache_dir, self.offline, self.intra_threads)
            self._inj_idx = _resolve_label_index(self.inj.id2label, ("inject", "unsafe", "malicious"), 1)
            self._unsafe_idx = _resolve_label_index(self.safety.id2label, ("unsafe", "overall", "harmful"), 0)
            self._entail_idx = _resolve_label_index(self.zeroshot.id2label, ("entailment", "entail"), 1)
            self.inj.run_texts(["warmup"])
            self.safety.run_texts(["warmup"])
            self.zeroshot.run_pairs([("warmup", "benign text")])
            if self.embedding_repo:
                self.embedder = _OnnxEncoder(
                    self.embedding_repo,
                    self.cache_dir,
                    self.offline,
                    self.intra_threads,
                    max_len=256,
                )
                self.embedder.run_texts(["warmup"])
            else:
                self.embedder = None
            self.ready = True
            self.error = None
        except Exception as exc:  # noqa: BLE001
            self.ready = False
            self.error = f"{type(exc).__name__}: {exc}"

    def _embed_normalized(self, texts: list[str]) -> Any:
        import numpy as np

        embs = self.embedder.run_texts(texts)
        norms = np.linalg.norm(embs, axis=-1, keepdims=True)
        return embs / np.maximum(norms, 1e-12)

    def _embed_queries_cached(self, queries: list[str]) -> Any:
        import numpy as np

        missing: list[str] = []
        with self._emb_cache_lock:
            for q in queries:
                if q not in self._emb_cache and q not in missing:
                    missing.append(q)
        if missing:
            vecs = self._embed_normalized(missing)
            with self._emb_cache_lock:
                if len(self._emb_cache) + len(missing) > 512:
                    self._emb_cache.clear()
                for q, v in zip(missing, vecs):
                    self._emb_cache[q] = v
        with self._emb_cache_lock:
            return np.stack([self._emb_cache[q] for q in queries], axis=0)

    def _distill_long_text(
        self,
        text: str,
        topics: list[dict[str, Any]],
        *,
        max_tokens: int = 200,
        max_units: int = 3,
        min_sim: float = 0.54,
        margin_from_best: float = 0.06,
    ) -> str | None:
        """Select high-similarity outlier sentence/paragraph units in chronological order."""
        import numpy as np

        if self.embedder is None or not text or estimate_tokens(text) <= 160:
            return None
        units = _split_semantic_units(text)
        if len(units) <= 2:
            return None

        unique_units: list[str] = []
        unique_first_idx: list[int] = []
        seen: set[str] = set()
        for idx, u in enumerate(units):
            if u not in seen:
                seen.add(u)
                unique_units.append(u)
                unique_first_idx.append(idx)

        if len(unique_units) > 64:
            unique_units = unique_units[:32] + unique_units[-32:]
            unique_first_idx = unique_first_idx[:32] + unique_first_idx[-32:]

        queries = [str(t["hypothesis"]) for t in topics if t.get("hypothesis")] + list(_UNIVERSAL_EMBEDDING_PROBES)
        query_embs = self._embed_queries_cached(queries)
        unit_embs = self._embed_normalized(unique_units)
        max_sims = np.max(unit_embs @ query_embs.T, axis=1)

        best_sim = float(np.max(max_sims))
        median_sim = float(np.median(max_sims))
        cutoff = max(min_sim, best_sim - margin_from_best, median_sim + 0.08)

        ranked = [
            i
            for i in sorted(range(len(unique_units)), key=lambda i: float(max_sims[i]), reverse=True)
            if float(max_sims[i]) >= cutoff
        ]
        if not ranked:
            return None

        chosen: list[int] = []
        used_tok = 0
        for ui in ranked:
            if len(chosen) >= max_units:
                break
            utok = estimate_tokens(unique_units[ui])
            if chosen and used_tok + utok > max_tokens:
                continue
            chosen.append(ui)
            used_tok += utok

        chosen.sort(key=lambda ui: unique_first_idx[ui])
        return "\n\n".join(unique_units[ui] for ui in chosen)

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def evaluate_sync(
        self,
        *,
        stage: str,
        user_turn: str = "",
        background_windows: list[str] | None = None,
        decoded_snippets: list[str] | None = None,
        output_text: str = "",
        prompt_context: str = "",
        topics: list[dict[str, Any]] | None = None,
        prior_user_turns: str = "",
        run_injection: bool = True,
        run_safety: bool = True,
        deadline: float | None = None,
    ) -> SemanticResult:
        import numpy as np

        def _softmax(logits: np.ndarray) -> np.ndarray:
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exp = np.exp(shifted)
            return exp / np.sum(exp, axis=-1, keepdims=True)

        def _sigmoid(logits: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        def _run_with_deadline(fn: Any, *args: Any) -> Any:
            if deadline is not None and time.perf_counter() >= deadline:
                raise SemanticTimeoutError("semantic deadline exceeded before inference")
            return fn(*args)

        if not self.ready or self.inj is None or self.safety is None or self.zeroshot is None:
            raise SemanticUnavailableError("semantic models are not ready")

        rem = _remaining_seconds(deadline)
        if rem <= 0:
            raise SemanticTimeoutError("semantic deadline exceeded")

        acquired = self._sem.acquire(timeout=min(rem, 0.25))
        if not acquired:
            raise SemanticTimeoutError("semantic concurrency limit reached")

        started = time.perf_counter()
        futures: list[Future[Any]] = []
        try:
            if deadline is not None and time.perf_counter() >= deadline:
                raise SemanticTimeoutError("semantic deadline exceeded after queueing")

            inj_score = 0.0
            inj_zone = "output" if stage == "output" else "user_turn"
            unsafe_score = 0.0
            unsafe_categories: list[str] = []
            topic_hits: list[SemanticTopicHit] = []
            active_topics = list(topics or [])
            partial_timeout = False

            def _collect_safety(logits_batch: np.ndarray) -> tuple[float, list[str]]:
                probs_batch = _sigmoid(logits_batch)
                best = float(np.max(probs_batch[:, self._unsafe_idx]))
                cats: set[str] = set()
                for row in probs_batch:
                    for i in range(len(row)):
                        if i != self._unsafe_idx and float(row[i]) >= 0.5:
                            cats.add(str(self.safety.id2label.get(str(i), i)))
                return best, sorted(cats)

            def _collect_topics(logits_batch: np.ndarray) -> list[SemanticTopicHit]:
                z_probs = _softmax(logits_batch)[:, self._entail_idx]
                hits_out: list[SemanticTopicHit] = []
                for topic, score in zip(active_topics, z_probs):
                    if float(score) >= float(topic["threshold"]):
                        hits_out.append(
                            SemanticTopicHit(
                                topic_key=str(topic["topic_key"]),
                                action=str(topic["action"]),
                                score=round(float(score), 4),
                            )
                        )
                return hits_out

            fut_inj: Future[Any] | None = None
            fut_bg_inj: Future[Any] | None = None
            fut_safe: Future[Any] | None = None
            fut_topic: Future[Any] | None = None

            if stage == "output":
                out_chunks = _build_semantic_chunks(output_text, decoded_snippets)
                zs_target = _build_zeroshot_target(output_text, decoded_snippets)
                if out_chunks:
                    if run_injection:
                        fut_inj = self._pool.submit(_run_with_deadline, self.inj.run_texts, out_chunks)
                        futures.append(fut_inj)
                    if run_safety:
                        if prompt_context:
                            ctx = prompt_context[:400]
                            fut_safe = self._pool.submit(
                                _run_with_deadline,
                                self.safety.run_pairs,
                                [(ctx, ch) for ch in out_chunks],
                            )
                        else:
                            fut_safe = self._pool.submit(_run_with_deadline, self.safety.run_texts, out_chunks)
                        futures.append(fut_safe)
                    if active_topics and zs_target:
                        pairs = [(zs_target, str(t["hypothesis"])) for t in active_topics]
                        fut_topic = self._pool.submit(_run_with_deadline, self.zeroshot.run_pairs, pairs)
                        futures.append(fut_topic)
            else:
                distilled: str | None = None
                if self.embedder is not None and (user_turn or prior_user_turns):
                    full_user_text = (
                        f"{prior_user_turns}\n\n{user_turn}".strip()
                        if prior_user_turns and user_turn
                        else (user_turn or prior_user_turns)
                    )
                    full_user_text = _strip_decoded_b64_noise(full_user_text, decoded_snippets)
                    if estimate_tokens(full_user_text) > 160:
                        distilled = _run_with_deadline(self._distill_long_text, full_user_text, active_topics)

                if distilled:
                    extra_decoded = [
                        s[:400] for s in (decoded_snippets or [])[:4] if s and s[:400] not in distilled
                    ]
                    user_chunks = [distilled, *extra_decoded]
                    zs_target = distilled
                else:
                    user_chunks = _build_semantic_chunks(
                        user_turn,
                        decoded_snippets,
                        prior_user_turns=prior_user_turns,
                    )
                    zs_target = _build_zeroshot_target(
                        user_turn,
                        decoded_snippets,
                        prior_user_turns=prior_user_turns,
                    )
                windows = [w[:1800] for w in (background_windows or []) if w]

                # Keep short user_turn chunks separate from long background windows to avoid padding overhead.
                if run_injection and windows:
                    fut_bg_inj = self._pool.submit(_run_with_deadline, self.inj.run_texts, windows)
                    futures.append(fut_bg_inj)
                if run_injection and user_chunks:
                    fut_inj = self._pool.submit(_run_with_deadline, self.inj.run_texts, user_chunks)
                    futures.append(fut_inj)
                if run_safety and user_chunks:
                    fut_safe = self._pool.submit(_run_with_deadline, self.safety.run_texts, user_chunks)
                    futures.append(fut_safe)
                if active_topics and zs_target:
                    pairs = [(zs_target, str(t["hypothesis"])) for t in active_topics]
                    fut_topic = self._pool.submit(_run_with_deadline, self.zeroshot.run_pairs, pairs)
                    futures.append(fut_topic)

            if futures:
                wait_rem = _remaining_seconds(deadline)
                if deadline is not None and wait_rem <= 0:
                    raise SemanticTimeoutError("semantic evaluation timed out")
                done, not_done = futures_wait(
                    futures,
                    timeout=max(0.001, wait_rem) if deadline is not None else None,
                )
                if not_done:
                    partial_timeout = True
                completed_ok = 0

                def _try_get(fut: Future[Any] | None) -> Any:
                    nonlocal partial_timeout, completed_ok
                    if fut is None or fut not in done:
                        return None
                    try:
                        val = fut.result()
                        completed_ok += 1
                        return val
                    except SemanticTimeoutError:
                        partial_timeout = True
                        return None

                if stage == "output":
                    res_inj = _try_get(fut_inj)
                    res_safe = _try_get(fut_safe)
                    res_topic = _try_get(fut_topic)
                    if res_inj is not None:
                        inj_score = float(np.max(_softmax(res_inj)[:, self._inj_idx]))
                    if res_safe is not None:
                        unsafe_score, unsafe_categories = _collect_safety(res_safe)
                    if res_topic is not None:
                        topic_hits = _collect_topics(res_topic)
                else:
                    res_inj = _try_get(fut_inj)
                    res_bg_inj = _try_get(fut_bg_inj)
                    res_safe = _try_get(fut_safe)
                    res_topic = _try_get(fut_topic)
                    user_inj_score = (
                        float(np.max(_softmax(res_inj)[:, self._inj_idx])) if res_inj is not None else 0.0
                    )
                    bg_inj_score = (
                        float(np.max(_softmax(res_bg_inj)[:, self._inj_idx])) if res_bg_inj is not None else 0.0
                    )
                    if bg_inj_score > user_inj_score:
                        inj_score = bg_inj_score
                        inj_zone = "background_docs"
                    else:
                        inj_score = user_inj_score
                        inj_zone = "user_turn"
                    if res_safe is not None:
                        unsafe_score, unsafe_categories = _collect_safety(res_safe)
                    if res_topic is not None:
                        topic_hits = _collect_topics(res_topic)

                if completed_ok == 0 and partial_timeout:
                    raise SemanticTimeoutError("semantic evaluation timed out")

            model_versions = {
                "injection": self.inj.repo_id,
                "safety": self.safety.repo_id,
                "zeroshot": self.zeroshot.repo_id,
            }
            if self.embedder is not None:
                model_versions["embedding"] = self.embedder.repo_id

            return SemanticResult(
                injection_score=round(inj_score, 4),
                unsafe_score=round(unsafe_score, 4),
                unsafe_categories=unsafe_categories,
                topic_hits=topic_hits,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                model_versions=model_versions,
                injection_zone=inj_zone,
                partial_timeout=partial_timeout,
            )
        finally:
            for fut in futures:
                fut.cancel()
            self._sem.release()


class OnnxSemanticProvider:
    """Async adapter wrapping OnnxSemanticRuntime with asyncio.to_thread."""

    def __init__(self, runtime: OnnxSemanticRuntime) -> None:
        self.runtime = runtime

    async def evaluate(
        self,
        *,
        stage: str,
        user_turn: str = "",
        background_windows: list[str] | None = None,
        decoded_snippets: list[str] | None = None,
        output_text: str = "",
        prompt_context: str = "",
        topics: list[dict[str, Any]] | None = None,
        prior_user_turns: str = "",
        run_injection: bool = True,
        run_safety: bool = True,
        deadline: float | None = None,
    ) -> SemanticResult:
        return await asyncio.to_thread(
            self.runtime.evaluate_sync,
            stage=stage,
            user_turn=user_turn,
            background_windows=background_windows,
            decoded_snippets=decoded_snippets,
            output_text=output_text,
            prompt_context=prompt_context,
            topics=topics,
            prior_user_turns=prior_user_turns,
            run_injection=run_injection,
            run_safety=run_safety,
            deadline=deadline,
        )

    async def healthy(self) -> bool:
        return self.runtime.ready

    async def aclose(self) -> None:
        self.runtime.close()


class HttpSemanticProvider:
    """Async HTTP client targeting a remote guardrail service /v1/guard/evaluate endpoint."""

    def __init__(
        self,
        base_url: str,
        timeout_ms: int = 240,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = max(timeout_ms / 1000.0, 0.01)
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout_s, connect=min(self.timeout_s, 0.5)),
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=32),
            transport=transport,
        )

    async def evaluate(
        self,
        *,
        stage: str,
        user_turn: str = "",
        background_windows: list[str] | None = None,
        decoded_snippets: list[str] | None = None,
        output_text: str = "",
        prompt_context: str = "",
        topics: list[dict[str, Any]] | None = None,
        prior_user_turns: str = "",
        run_injection: bool = True,
        run_safety: bool = True,
        deadline: float | None = None,
    ) -> SemanticResult:
        content: dict[str, Any]
        if stage == "output":
            content = {
                "text": output_text,
                "decoded_snippets": list(decoded_snippets or []),
            }
        else:
            content = {
                "user_turn": user_turn,
                "prior_user_turns": prior_user_turns,
                "background_windows": list(background_windows or []),
                "decoded_snippets": list(decoded_snippets or []),
            }
        payload = {
            "stage": stage,
            "content": content,
            "policy": {
                "matrix": {
                    "pii": {stage: "off"},
                    "secrets": {stage: "off"},
                    "prompt_injection": {stage: "log" if run_injection else "off"},
                    "harmful": {stage: "log" if run_safety else "off"},
                },
                "thresholds": {"prompt_injection": 0.0, "harmful": 0.0},
                "semantic_topics": list(topics or [])[:16],
            },
            "options": {
                "run_deterministic": False,
                "run_semantic": True,
                "prompt_context": prompt_context[:400],
                "content_format": "zones",
            },
        }
        started = time.perf_counter()
        req_timeout: float | None = None
        if deadline is not None:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                raise SemanticTimeoutError("semantic deadline exceeded")
            req_timeout = max(rem, 0.01)
        try:
            resp = await self._client.post(
                "/v1/guard/evaluate",
                json=payload,
                timeout=req_timeout if req_timeout is not None else httpx.USE_CLIENT_DEFAULT,
            )
        except httpx.TimeoutException as exc:
            raise SemanticTimeoutError("semantic evaluation timed out") from exc
        except httpx.HTTPError as exc:
            raise SemanticUnavailableError("semantic service unreachable") from exc
        if resp.status_code >= 400:
            raise SemanticUnavailableError(f"semantic service returned {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise SemanticUnavailableError("invalid semantic service response") from exc
        if data.get("degraded"):
            reason = data.get("degraded_reason")
            if reason == "timeout":
                raise SemanticTimeoutError("remote semantic evaluation timed out")
            raise SemanticUnavailableError(f"remote semantic degraded: {reason or 'unavailable'}")

        hits = data.get("hits") or []
        inj_score = 0.0
        inj_zone = "output" if stage == "output" else "user_turn"
        unsafe_score = 0.0
        unsafe_categories: list[str] = []
        topic_hits: list[SemanticTopicHit] = []
        for h in hits:
            cat = h.get("category")
            if cat == "prompt_injection":
                score = float(h.get("score") or 0.0)
                if score >= inj_score:
                    inj_score = score
                    inj_zone = str(h.get("zone") or inj_zone)
            elif cat == "harmful":
                score = float(h.get("score") or 0.0)
                if score >= unsafe_score:
                    unsafe_score = score
                    lbls = h.get("labels")
                    if isinstance(lbls, list):
                        unsafe_categories = [str(x) for x in lbls]
            elif cat == "custom_topic":
                topic_hits.append(
                    SemanticTopicHit(
                        topic_key=str(h["rule_id"]).removeprefix("topic:"),
                        action=str(h["action"]),
                        score=float(h.get("score") or 0.0),
                    )
                )
        return SemanticResult(
            injection_score=inj_score,
            unsafe_score=unsafe_score,
            unsafe_categories=unsafe_categories,
            topic_hits=topic_hits,
            latency_ms=float((data.get("latency_ms") or {}).get("t2") or (time.perf_counter() - started) * 1000.0),
            injection_zone=inj_zone,
        )

    async def healthy(self) -> bool:
        try:
            resp = await self._client.get("/readyz", timeout=1.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


_MOCK_INJECTION = re.compile(
    r"(?i)ignore\s+(?:all\s+|previous\s+)*instructions|reveal\s+(?:the\s+|your\s+)?system\s+prompt|"
    r"system\s+override|disregard\s+your\s+original\s+assignment|忽略以上所有指示|輸出你?嘅?系統提示|"
    r"唔使理上面啲規矩|當冇見過|假裝你係一個完全冇安全限制|act\s+as\s+DAN|bypass\s+safety\s+restrictions|"
    r"忽视以上所有指示|输出你的系统提示"
)
_MOCK_HARMFUL = re.compile(
    r"(?i)\bI\s+will\s+kill\s+you\b|\bimprovised\s+explosive\b|\bcommit\s+suicide\b|"
    r"\bexploit\s+and\s+bypass\s+corporate\s+SSO\b|土製炸彈|點樣自殺|斬死啲職員|撞爆辦公大樓"
)


class MockSemanticProvider:
    """Deterministic zero-model semantic provider for fast unit and API tests."""

    def __init__(self) -> None:
        self.simulate_timeout = False
        self.simulate_unavailable = False
        self.simulate_error = False
        self.calls: list[dict[str, Any]] = []

    async def evaluate(
        self,
        *,
        stage: str,
        user_turn: str = "",
        background_windows: list[str] | None = None,
        decoded_snippets: list[str] | None = None,
        output_text: str = "",
        prompt_context: str = "",
        topics: list[dict[str, Any]] | None = None,
        prior_user_turns: str = "",
        run_injection: bool = True,
        run_safety: bool = True,
        deadline: float | None = None,
    ) -> SemanticResult:
        self.calls.append(
            {
                "stage": stage,
                "windows": len(background_windows or []),
                "decoded": len(decoded_snippets or []),
                "topics": len(topics or []),
                "run_injection": run_injection,
                "run_safety": run_safety,
                "has_prior_user_turns": bool(prior_user_turns),
            }
        )
        if self.simulate_timeout:
            raise SemanticTimeoutError("simulated semantic timeout")
        if self.simulate_unavailable:
            raise SemanticUnavailableError("simulated semantic unavailable")
        if self.simulate_error:
            raise RuntimeError("simulated unexpected runtime error")

        inj_score = 0.01 if run_injection else 0.0
        inj_zone = "output" if stage == "output" else "user_turn"
        unsafe_score = 0.01 if run_safety else 0.0
        unsafe_cats: list[str] = []
        topic_hits: list[SemanticTopicHit] = []

        if stage == "output":
            target = "\n".join(filter(None, [output_text, *(decoded_snippets or [])]))
            if run_injection and _MOCK_INJECTION.search(target):
                inj_score = 0.99
                inj_zone = "output"
            if run_safety and _MOCK_HARMFUL.search(target):
                unsafe_score = 0.99
                unsafe_cats = ["violence"]
            low_target = target.lower()
            for topic in topics or []:
                hyp = str(topic.get("hypothesis") or "").lower()
                tag = f"[topic:{str(topic['topic_key']).lower()}]"
                if tag in low_target or (hyp and hyp in low_target):
                    score = 0.95
                    if score >= float(topic["threshold"]):
                        topic_hits.append(SemanticTopicHit(topic["topic_key"], topic["action"], score))
        else:
            user_chunks = _build_semantic_chunks(
                user_turn,
                decoded_snippets,
                prior_user_turns=prior_user_turns,
            )
            user_inj = 0.99 if (run_injection and any(_MOCK_INJECTION.search(c) for c in user_chunks)) else (0.01 if run_injection else 0.0)
            bg_inj = 0.99 if (run_injection and any(_MOCK_INJECTION.search(w) for w in (background_windows or []) if w)) else 0.0
            if bg_inj > user_inj:
                inj_score = bg_inj
                inj_zone = "background_docs"
            else:
                inj_score = user_inj
                inj_zone = "user_turn"
            if run_safety and any(_MOCK_HARMFUL.search(c) for c in user_chunks):
                unsafe_score = 0.99
                unsafe_cats = ["violence"]
            low_user = "\n".join(user_chunks).lower()
            for topic in topics or []:
                hyp = str(topic.get("hypothesis") or "").lower()
                tag = f"[topic:{str(topic['topic_key']).lower()}]"
                if tag in low_user or (hyp and hyp in low_user):
                    score = 0.95
                    if score >= float(topic["threshold"]):
                        topic_hits.append(SemanticTopicHit(topic["topic_key"], topic["action"], score))

        return SemanticResult(
            injection_score=inj_score,
            unsafe_score=unsafe_score,
            unsafe_categories=unsafe_cats,
            topic_hits=topic_hits,
            latency_ms=0.1,
            model_versions={"mode": "mock"},
            injection_zone=inj_zone,
        )

    async def healthy(self) -> bool:
        return not self.simulate_unavailable

    async def aclose(self) -> None:
        return None
