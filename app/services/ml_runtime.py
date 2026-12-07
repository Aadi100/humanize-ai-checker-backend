import importlib.util
from functools import lru_cache
from typing import Any


def is_ml_installed() -> bool:
    """Return True if both torch and transformers are importable."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


@lru_cache(maxsize=2)
def load_hf_detector(model_name: str) -> tuple[Any, Any]:
    """Lazy-load and cache a Hugging Face sequence classification detector."""
    if not is_ml_installed():
        raise RuntimeError(
            "Local Hugging Face dependencies (torch, transformers) are not installed. "
            "Install them with: pip install -r requirements-ml.txt"
        )
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


@lru_cache(maxsize=2)
def load_hf_paraphraser(model_name: str) -> tuple[Any, Any]:
    """Lazy-load and cache a Hugging Face seq2seq paraphrasing model."""
    if not is_ml_installed():
        raise RuntimeError(
            "Local Hugging Face dependencies (torch, transformers) are not installed. "
            "Install them with: pip install -r requirements-ml.txt"
        )
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model
