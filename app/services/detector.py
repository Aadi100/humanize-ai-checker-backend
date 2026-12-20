"""Neural AI-text detector.

Runs desklib/ai-text-detector-v1.01 (MIT licence): a DeBERTa-v3-large encoder fine-tuned on the
RAID benchmark, with mean pooling and a single-logit head. sigmoid(logit) = P(AI-generated).
https://huggingface.co/desklib/ai-text-detector-v1.01

The model loads once per process (about 1.8 GB of RAM) on a background thread at startup.
Inference is serialised behind a lock so concurrent requests can't multiply memory use.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

from app.config import get_settings

logger = logging.getLogger(__name__)

MODEL_MAX_TOKENS = 768  # positions the model was trained with
BATCH_SIZE = 4
BUSY_TIMEOUT_SECONDS = 90.0
SCORE_CACHE_SIZE = 2048  # remembered scores (a 32-byte hash and a float each, never the text)

DetectorState = Literal["not_installed", "loading", "ready", "error"]


class DetectorUnavailable(Exception):
    """The model can't serve requests right now; `message` is safe to show to users."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def ml_packages_installed() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))


def _build_model_class():
    """Defined lazily so importing this module never requires torch."""
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel, PreTrainedModel

    class DesklibAIDetectionModel(PreTrainedModel):
        # Architecture from the model card: encoder -> masked mean pooling -> Linear(hidden, 1).
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)
            self.init_weights()

        def forward(self, input_ids, attention_mask=None):
            hidden = self.model(input_ids, attention_mask=attention_mask)[0]
            mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            return self.classifier(pooled)

    return DesklibAIDetectionModel


class AIDetector:
    def __init__(self) -> None:
        self._state: DetectorState = "loading"
        self._error = ""
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._background_started = False
        self._infer_lock = threading.Lock()
        # The model is deterministic, so a text it has already scored never needs scoring again
        # (e.g. the humanizer's winning version, or "Check AI" on text that was just humanized).
        # Only a SHA-256 of each text is kept, never the text itself.
        self._score_cache: OrderedDict[bytes, float] = OrderedDict()
        self._cache_lock = threading.Lock()

    # --- lifecycle -------------------------------------------------------------

    @property
    def state(self) -> DetectorState:
        if not ml_packages_installed():
            return "not_installed"
        return self._state

    def start_background_load(self) -> None:
        if self.state == "loading" and self._model is None and not self._background_started:
            self._background_started = True
            threading.Thread(target=self._load, name="ai-detector-load", daemon=True).start()

    def _load(self) -> None:
        with self._load_lock:
            if self._model is not None or not ml_packages_installed():
                return
            self._state = "loading"
            try:
                with warnings.catch_warnings():
                    # DeBERTa's code in transformers uses torch.jit.script, which newer PyTorch flags
                    # with a FutureWarning (deprecated; "not supported in Python 3.14+"). It still
                    # works, so this one notice is hidden; every other warning is still logged.
                    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)
                    import torch
                    from transformers import AutoTokenizer

                    settings = get_settings()
                    threads = settings.detector_threads or max(1, (os.cpu_count() or 2) // 2)
                    torch.set_num_threads(threads)
                    revision = settings.hf_detector_revision or None
                    tokenizer = AutoTokenizer.from_pretrained(settings.hf_detector_model, revision=revision)
                    model = _build_model_class().from_pretrained(
                        settings.hf_detector_model, revision=revision, use_safetensors=True
                    )
                model.eval()
                self._tokenizer, self._model = tokenizer, model
                self._state = "ready"
                logger.info("AI detector loaded (%s, %d threads)", settings.hf_detector_model, threads)
            except Exception as exc:  # pragma: no cover - depends on files on disk
                self._state = "error"
                self._error = str(exc)
                logger.exception("Failed to load the AI detector model")

    def assert_ready(self) -> None:
        """Raise DetectorUnavailable unless the model can score right now (never loads anything).
        Lets callers refuse a request before spending money on other work."""
        state = self.state
        if state == "ready":
            return
        if state == "not_installed":
            raise DetectorUnavailable("The AI detector isn't installed on this server yet.")
        if state == "error":
            raise DetectorUnavailable("The AI detector failed to load on the server. Please try again later.")
        raise DetectorUnavailable("The AI detector is still starting up. Please try again in a minute.")

    def _ensure_ready(self) -> None:
        state = self.state
        if state == "not_installed":
            raise DetectorUnavailable("The AI detector isn't installed on this server yet.")
        if self._model is None and self._state == "loading":
            if self._background_started:
                # Don't hold request threads while the startup load runs.
                raise DetectorUnavailable("The AI detector is still starting up. Please try again in a minute.")
            self._load()  # first use without startup warm-up (scripts, tests): load synchronously
        if self._state == "error":
            raise DetectorUnavailable("The AI detector failed to load on the server. Please try again later.")
        if self._model is None:
            raise DetectorUnavailable("The AI detector is still starting up. Please try again in a minute.")

    # --- inference -------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        self._ensure_ready()
        return len(self._tokenizer(text, add_special_tokens=False)["input_ids"])

    def probabilities(
        self, texts: list[str], progress: Callable[[int, int], None] | None = None
    ) -> list[float]:
        """P(AI-generated) for each text, 0..1. Texts longer than the model window are truncated,
        so callers should pass chunks of at most ~700 tokens.

        Texts scored before are answered from the cache. `progress(done, total)` is called after
        each model batch, with counts over the texts that actually need the model."""
        self._ensure_ready()
        if not texts:
            return []

        keys = [hashlib.sha256(t.encode("utf-8")).digest() for t in texts]
        known: dict[bytes, float] = {}
        with self._cache_lock:
            for key in keys:
                if key in self._score_cache:
                    self._score_cache.move_to_end(key)
                    known[key] = self._score_cache[key]

        todo: dict[bytes, str] = {}  # unique texts the model still has to score
        for key, text in zip(keys, texts):
            if key not in known and key not in todo:
                todo[key] = text

        if todo:
            scored = self._score_uncached(list(todo.values()), progress)
            with self._cache_lock:
                for key, prob in zip(todo, scored):
                    self._score_cache[key] = prob
                    self._score_cache.move_to_end(key)
                while len(self._score_cache) > SCORE_CACHE_SIZE:
                    self._score_cache.popitem(last=False)
            known.update(zip(todo, scored))
        return [known[key] for key in keys]

    def _score_uncached(
        self, texts: list[str], progress: Callable[[int, int], None] | None
    ) -> list[float]:
        import torch

        if not self._infer_lock.acquire(timeout=BUSY_TIMEOUT_SECONDS):
            raise DetectorUnavailable("The AI detector is busy right now. Please try again in a moment.")
        try:
            # Sort by length so each batch pads to similar lengths, then restore order.
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            scored: dict[int, float] = {}
            if progress:
                progress(0, len(texts))
            for start in range(0, len(order), BATCH_SIZE):
                idx = order[start : start + BATCH_SIZE]
                enc = self._tokenizer(
                    [texts[i] for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=MODEL_MAX_TOKENS,
                    return_tensors="pt",
                )
                with torch.inference_mode():
                    logits = self._model(enc["input_ids"], attention_mask=enc["attention_mask"])
                probs = torch.sigmoid(logits).squeeze(-1).tolist()
                for i, p in zip(idx, probs if isinstance(probs, list) else [probs]):
                    scored[i] = float(p)
                if progress:
                    progress(len(scored), len(texts))
            return [scored[i] for i in range(len(texts))]
        finally:
            self._infer_lock.release()


detector = AIDetector()
