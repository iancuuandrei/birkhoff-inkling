"""Zero-disk background-prefetched HuggingFace FineWeb-Edu (sample-100BT) token streamer."""

from __future__ import annotations

import queue
import threading
from typing import Any

import numpy as np
import torch


class StreamingFineWebEduLoader:
    """Streams FineWeb-Edu (up to 100B+ tokens) on the fly with tiktoken in a background thread.

    Requires zero local disk storage — ideal for 15B-30B token hero runs on Colab.
    """

    def __init__(
        self,
        batch_size: int,
        seq_len: int,
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        subset: str = "sample-100BT",
        split: str = "train",
        seed: int = 42,
        skip_docs: int = 0,
        prefetch_batches: int = 16,
        tokenizer_name: str = "gpt2",
    ) -> None:
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.dataset_name = dataset_name
        self.subset = subset
        self.split = split
        self.seed = seed
        self.docs_consumed = skip_docs
        self.tokenizer_name = tokenizer_name

        self._queue: queue.Queue[tuple[torch.Tensor, torch.Tensor] | BaseException] = queue.Queue(
            maxsize=prefetch_batches
        )
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            from datasets import load_dataset

            from .tokenizer import get_tokenizer

            tok = get_tokenizer(self.tokenizer_name)
            eot = tok.eot_id

            ds = load_dataset(self.dataset_name, name=self.subset, split=self.split, streaming=True)
            ds = ds.shuffle(seed=self.seed, buffer_size=10_000)
            if self.docs_consumed > 0:
                ds = ds.skip(self.docs_consumed)

            span = self.batch_size * self.seq_len + 1
            buf: list[int] = []

            for doc in ds:
                if self._stop_event.is_set():
                    return
                text = doc.get("text", "")
                if text:
                    buf.append(eot)
                    buf.extend(tok.encode(text))
                self.docs_consumed += 1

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
        return {"docs_consumed": self.docs_consumed}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.docs_consumed = int(state.get("docs_consumed", 0))
