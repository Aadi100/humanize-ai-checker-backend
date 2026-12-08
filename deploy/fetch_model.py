"""Download the AI detector model (HF_DETECTOR_MODEL in .env) into HF_HOME.

Run from the backend folder by the deploy scripts. The API service runs with HF_HUB_OFFLINE=1,
so it only ever loads what this script downloaded.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download  # noqa: E402

from app.config import get_settings  # noqa: E402

settings = get_settings()
path = snapshot_download(
    settings.hf_detector_model,
    revision=settings.hf_detector_revision or None,
    allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
)
print(f"Detector model ready: {settings.hf_detector_model} -> {path}")
