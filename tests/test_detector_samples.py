"""Regression tests for the heuristic AI checker against labelled AI and human samples."""
import pytest
from app.services.checker import analyze_text
from tests.data.detector_samples import AI_SAMPLES, HUMAN_FORMAL_SAMPLES, HUMAN_SAMPLES

HUMAN = {**HUMAN_SAMPLES, **HUMAN_FORMAL_SAMPLES}


@pytest.mark.parametrize("name", sorted(AI_SAMPLES))
def test_ai_samples_are_flagged(name):
    result = analyze_text(AI_SAMPLES[name])
    assert result.overall_score >= 65, f"{name} scored {result.overall_score} ({result.verdict})"


@pytest.mark.parametrize("name", sorted(HUMAN))
def test_human_samples_are_not_flagged(name):
    """False positives matter most: real human writing must never read as likely AI."""
    result = analyze_text(HUMAN[name])
    assert result.overall_score < 38, f"{name} scored {result.overall_score} ({result.verdict})"


def test_every_ai_sample_outscores_every_human_sample():
    lowest_ai = min(analyze_text(t).overall_score for t in AI_SAMPLES.values())
    highest_human = max(analyze_text(t).overall_score for t in HUMAN.values())
    assert lowest_ai - highest_human >= 25
