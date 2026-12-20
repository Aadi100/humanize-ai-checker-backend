"""The benchmark's comparison logic (the benchmark itself needs the real model and API)."""
import pytest

from benchmarks.run import compare, load_texts, parse_combos, summarize


def _humanizer(median_after, pass_rate):
    return {"humanizer": {"count": 5, "median_after": median_after, "pass_rate": pass_rate}}


def test_summarize_ignores_failed_rows():
    rows = [
        {"before": 98.0, "after": 10.0, "seconds": 12.0, "tokens_in": 100, "tokens_out": 50},
        {"before": 96.0, "after": 40.0, "seconds": 20.0, "tokens_in": 100, "tokens_out": 150},
        {"error": "timeout"},
    ]
    summary = summarize(rows)
    assert summary["count"] == 2 and summary["errors"] == 1
    assert summary["median_after"] == 25.0 and summary["worst_after"] == 40.0
    assert summary["pass_rate"] == 0.5 and summary["tokens_per_text"] == 200


def test_summarize_with_no_successes():
    assert summarize([{"error": "x"}]) == {"count": 0, "errors": 1}


def test_compare_passes_when_equal_or_better():
    base = {"detector": {"ai_flagged_rate": 1.0, "human_passed_rate": 0.83}, **_humanizer(20.0, 0.8)}
    better = {"detector": {"ai_flagged_rate": 1.0, "human_passed_rate": 0.9}, **_humanizer(15.0, 0.9)}
    assert compare(base, base) == []
    assert compare(better, base) == []


def test_compare_reports_each_regression():
    base = {"detector": {"ai_flagged_rate": 1.0, "human_passed_rate": 0.83}, **_humanizer(20.0, 0.8)}
    worse = {"detector": {"ai_flagged_rate": 0.8, "human_passed_rate": 0.6}, **_humanizer(40.0, 0.4)}
    problems = compare(worse, base)
    assert len(problems) == 4
    assert any("AI texts flagged" in p for p in problems)
    assert any("median score rose" in p for p in problems)


def test_compare_tolerates_small_noise():
    base = _humanizer(20.0, 0.8)
    assert compare(_humanizer(24.0, 0.75), base) == []


def test_parse_combos():
    assert parse_combos("natural:medium, academic:strong") == [("natural", "medium"), ("academic", "strong")]
    with pytest.raises(SystemExit):
        parse_combos("angry:medium")


def test_load_texts_includes_bundled_samples():
    ai, human = load_texts()
    assert len(ai) >= 14 and len(human) >= 18
