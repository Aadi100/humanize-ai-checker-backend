"""Accuracy check for the real detector model on labelled AI and human samples.

Slow and needs the model files, so it is skipped unless RUN_MODEL_TESTS=1:
    RUN_MODEL_TESTS=1 python -m pytest tests/test_detector_samples.py -s
"""
import os
import time

import pytest

from app.services.checker import analyze_text
from tests.data.detector_samples import AI_SAMPLES, HUMAN_FORMAL_SAMPLES, HUMAN_SAMPLES

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to run the real model"),
]

HUMAN = {**HUMAN_SAMPLES, **HUMAN_FORMAL_SAMPLES}


def test_model_separates_ai_from_human_samples():
    rows = []
    for label, samples in (("AI", AI_SAMPLES), ("human", HUMAN)):
        for name, text in sorted(samples.items()):
            start = time.perf_counter()
            score = analyze_text(text).overall_score
            rows.append((label, name, score, time.perf_counter() - start))
    for label, name, score, secs in rows:
        print(f"{label:6} {score:5.1f}  {secs:5.2f}s  {name}")

    ai = [s for label, _, s, _ in rows if label == "AI"]
    human = [s for label, _, s, _ in rows if label == "human"]
    ai_hits = sum(s >= 50 for s in ai) / len(ai)
    human_ok = sum(s < 50 for s in human) / len(human)
    print(f"AI flagged: {ai_hits:.0%}   human passed: {human_ok:.0%}")
    assert ai_hits >= 0.8
    assert human_ok >= 0.8
