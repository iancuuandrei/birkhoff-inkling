"""2-Stage WSD Curated Multi-Source Token Streamer (ClimbMix / DCLM / FineWeb-Edu / FineMath / Stack-Edu / Cosmopedia).

Supports dynamic live switching from Stage 1 (Stable foundation mix) to Stage 2 (WSD decay-phase
high-signal annealing mix) with zero local disk footprint and pluggable tokenizers (SmolLM2 49k,
GPT-2 50k, Dolma2 100k, etc.).
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .tokenizer import get_tokenizer


@dataclass(frozen=True)
class StreamSourceSpec:
    name: str
    dataset: str
    subset: str | None = None
    split: str = "train"
    text_field: str = "text"


# Verified ungated HuggingFace raw-text dataset coordinates
CURATED_SOURCES: dict[str, StreamSourceSpec] = {
    "climbmix": StreamSourceSpec(
        name="climbmix",
        dataset="karpathy/climbmix-400b-shuffle",
        subset=None,
        text_field="text",
    ),
    "dclm": StreamSourceSpec(
        name="dclm",
        dataset="mlfoundations/dclm-baseline-1.0",
        subset=None,
        text_field="text",
    ),
    "fineweb_edu": StreamSourceSpec(
        name="fineweb_edu",
        dataset="HuggingFaceFW/fineweb-edu",
        subset="sample-100BT",
        text_field="text",
    ),
    "cosmopedia": StreamSourceSpec(
        name="cosmopedia",
        dataset="HuggingFaceTB/smollm-corpus",
        subset="cosmopedia-v2",
        text_field="text",
    ),
    "finemath": StreamSourceSpec(
        name="finemath",
        dataset="HuggingFaceTB/finemath",
        subset="finemath-4plus",
        text_field="text",
    ),
    "stack_edu": StreamSourceSpec(
        name="stack_edu",
        dataset="OpenCoder-LLM/opc-fineweb-code-corpus",
        subset=None,
        text_field="text",
    ),
    "stack_code": StreamSourceSpec(
        name="stack_code",
        dataset="bigcode/the-stack-smol-xl",
        subset=None,
        text_field="content",
    ),
}

# Stage 1 (WSD Stable: first 80-85%) and Stage 2 (WSD Annealing Decay: final 15-20%)
WSD_MIX_PRESETS: dict[str, dict[str, dict[str, float]]] = {
    # Max-benchmark research recipe (uses ClimbMix CC-BY-NC-4.0 + Math + Code + Textbooks)
    "climbmix_wsd": {
        "stable": {
            "climbmix": 0.75,
            "stack_edu": 0.15,
            "finemath": 0.10,
        },
        "anneal": {
            "climbmix": 0.35,
            "cosmopedia": 0.15,
            "finemath": 0.20,
            "stack_edu": 0.20,
            "fineweb_edu": 0.10,
        },
    },
    # 100% commercially permissive ODC-By / CC-BY-4.0 recipe
    "permissive_wsd": {
        "stable": {
            "dclm": 0.40,
            "fineweb_edu": 0.35,
            "stack_edu": 0.15,
            "finemath": 0.10,
        },
        "anneal": {
            "fineweb_edu": 0.25,
            "dclm": 0.15,
            "cosmopedia": 0.15,
            "finemath": 0.25,
            "stack_edu": 0.20,
        },
    },
}


def _extract_text(doc: dict[str, Any], preferred_field: str) -> str:
    val = doc.get(preferred_field)
    if isinstance(val, str) and val:
        return val
    for alt in ("text", "content", "problem", "code"):
        v = doc.get(alt)
        if isinstance(v, str) and v:
            return v
    return ""


class CuratedWSDMixLoader:
    """Background-prefetched 2-stage WSD multi-source mixture streamer with resilient fallback."""

    def __init__(
        self,
        batch_size: int,
        seq_len: int,
        mix_preset: str = "climbmix_wsd",
        tokenizer_name: str = "HuggingFaceTB/SmolLM2-1.7B",
        seed: int = 42,
        initial_phase: str = "stable",
        prefetch_batches: int = 32,
        tokenize_batch_docs: int = 32,
        lazy_start: bool = False,
        custom_iterators: dict[str, Any] | None = None,
    ) -> None:
        if mix_preset not in WSD_MIX_PRESETS:
            raise ValueError(f"Unknown mix_preset '{mix_preset}'. Available: {', '.join(WSD_MIX_PRESETS)}")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.mix_preset = mix_preset
        self.tokenizer_name = tokenizer_name
        self.seed = seed
        self._phase = initial_phase
        self._phase_lock = threading.Lock()
        self.docs_consumed = 0
        self._tokenize_batch_docs = max(1, int(tokenize_batch_docs))
        self._custom_iterators = custom_iterators

        self._queue: queue.Queue[tuple[torch.Tensor, torch.Tensor] | BaseException] = queue.Queue(
            maxsize=prefetch_batches
        )
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        if not lazy_start:
            self._ensure_started()

    def _ensure_started(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    @property
    def phase(self) -> str:
        with self._phase_lock:
            return self._phase

    def set_phase(self, phase: str) -> None:
        if phase not in ("stable", "anneal"):
            raise ValueError(f"phase must be 'stable' or 'anneal', got '{phase}'")
        with self._phase_lock:
            if self._phase != phase:
                print(f"[data] CuratedWSDMixLoader({self.mix_preset}): switching mixture {self._phase} -> {phase}")
                self._phase = phase

    def _open_source_iter(self, key: str, rng_offset: int = 0):
        if self._custom_iterators is not None:
            return iter(self._custom_iterators[key])
        from datasets import load_dataset

        spec = CURATED_SOURCES[key]
        kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
        if spec.subset is not None:
            kwargs["name"] = spec.subset
        ds = load_dataset(spec.dataset, **kwargs)
        ds = ds.shuffle(seed=self.seed + rng_offset, buffer_size=4_096)
        return iter(ds)

    def _worker(self) -> None:
        try:
            tok = get_tokenizer(self.tokenizer_name)
            eot = tok.eot_id
            rng = np.random.default_rng(self.seed)
            mix_cfg = WSD_MIX_PRESETS[self.mix_preset]

            iters: dict[str, Any] = {}
            failed: set[str] = set()
            err_counts: dict[str, int] = {}
            span = self.batch_size * self.seq_len + 1
            buf: list[int] = []
            pending_texts: list[str] = []

            def _ensure_iter(key: str):
                if key in failed:
                    return None
                if key not in iters:
                    try:
                        iters[key] = self._open_source_iter(key, rng_offset=len(iters) * 31)
                    except Exception as exc:
                        print(f"[data][warn] Source '{key}' unavailable ({exc}); redistributing weight.")
                        failed.add(key)
                        return None
                return iters[key]

            def _flush_pending_texts() -> None:
                if not pending_texts:
                    return
                if hasattr(tok, "encode_batch"):
                    encoded_list = tok.encode_batch(pending_texts)
                else:
                    encoded_list = [tok.encode(t) for t in pending_texts]
                pending_texts.clear()
                for ids in encoded_list:
                    buf.append(eot)
                    buf.extend(ids)

            while not self._stop_event.is_set():
                cur_phase = self.phase
                weights_map = {k: w for k, w in mix_cfg[cur_phase].items() if k not in failed}
                if not weights_map:
                    # Final fallback to FineWeb-Edu if every configured source failed
                    if "fineweb_edu" not in failed:
                        weights_map = {"fineweb_edu": 1.0}
                    else:
                        raise RuntimeError(f"All streaming sources failed for preset '{self.mix_preset}'.")

                keys = list(weights_map.keys())
                probs = np.asarray([weights_map[k] for k in keys], dtype=np.float64)
                probs = probs / probs.sum()
                chosen = str(rng.choice(keys, p=probs))

                it = _ensure_iter(chosen)
                if it is None:
                    continue

                try:
                    doc = next(it)
                    err_counts[chosen] = 0
                except StopIteration:
                    # Restart exhausted stream cleanly
                    iters.pop(chosen, None)
                    it = _ensure_iter(chosen)
                    if it is None:
                        continue
                    try:
                        doc = next(it)
                    except StopIteration:
                        failed.add(chosen)
                        continue
                except Exception as exc:
                    n_err = err_counts.get(chosen, 0) + 1
                    err_counts[chosen] = n_err
                    iters.pop(chosen, None)
                    if n_err >= 5:
                        print(f"[data][warn] Stream error on '{chosen}' ({n_err}x: {exc}); disabling source.")
                        failed.add(chosen)
                    else:
                        backoff = min(8.0, 1.5 ** n_err)
                        print(f"[data][warn] Transient stream error on '{chosen}' ({n_err}/5: {exc}); retrying in {backoff:.1f}s.")
                        time.sleep(backoff)
                    continue

                pref = CURATED_SOURCES[chosen].text_field if chosen in CURATED_SOURCES else "text"
                text = _extract_text(doc, pref) if isinstance(doc, dict) else str(doc)
                if text:
                    pending_texts.append(text)
                self.docs_consumed += 1

                # Batch-tokenize for 10x faster Rust parallel BPE with minimal GIL contention
                if len(pending_texts) >= self._tokenize_batch_docs or (
                    self._queue.empty() and len(pending_texts) >= 4
                ):
                    _flush_pending_texts()

                while len(buf) >= span:
                    chunk = np.asarray(buf[:span], dtype=np.int64)
                    del buf[: self.batch_size * self.seq_len]
                    x = torch.from_numpy(chunk[:-1]).view(self.batch_size, self.seq_len)
                    y = torch.from_numpy(chunk[1:]).view(self.batch_size, self.seq_len)
                    self._queue.put((x, y))
                    if self._stop_event.is_set():
                        return
        except BaseException as exc:
            self._queue.put(exc)

    def next_batch(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_started()
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        x, y = item
        if str(device) != "cpu":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y

    def close(self) -> None:
        self._stop_event.set()

    def state_dict(self) -> dict[str, Any]:
        return {"docs_consumed": self.docs_consumed, "phase": self.phase}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.docs_consumed = int(state.get("docs_consumed", 0))
        if self.docs_consumed > 0 and self._thread is None:
            # Advance streaming shuffle seed deterministically so resumed runs read fresh documents
            self.seed = self.seed + 1009 + (self.docs_consumed % 100_000)
        if "phase" in state and state["phase"] in ("stable", "anneal"):
            self.set_phase(state["phase"])
