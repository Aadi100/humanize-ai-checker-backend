"""Regression benchmark for the AI detector and the humanizer.

Run it before and after every change to the prompts, the detector or the ranking, and on the
server after each deploy:

    python -m benchmarks.run --detector-only            # no API key needed: does the detector still separate AI from human?
    python -m benchmarks.run --save                     # also humanizes every AI sample (uses the rewriting API)
    python -m benchmarks.run --combos natural:medium,academic:strong --limit 10
    python -m benchmarks.run --baseline benchmarks/results/baseline.json   # exit code 1 on a regression

Texts: the labelled samples in tests/data plus any *.txt in benchmarks/private/ (git-ignored).
Name private files ai_*.txt for AI-written texts and human_*.txt for human ones; anything else is
treated as an AI text to humanize. 20-30 of your own essays, emails, stories and technical pieces
make a far better test set than the bundled ones.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.services.checker import analyze_text, overall_score
from app.services.detector import detector
from app.services.humanizer import humanize_until_clear, is_humanizer_enabled
from tests.data.detector_samples import AI_SAMPLES, HUMAN_FORMAL_SAMPLES, HUMAN_SAMPLES

ROOT = Path(__file__).parent
PRIVATE_DIR = ROOT / "private"
RESULTS_DIR = ROOT / "results"

PASS_SCORE = 30.0          # a humanized text should score below this
DETECTOR_THRESHOLD = 50.0  # AI/human decision point used for the detector report
# Regression limits against a baseline run
MAX_MEDIAN_RISE = 5.0      # median "after" score may not rise by more than this many points
MAX_PASS_RATE_DROP = 0.10  # share of texts under PASS_SCORE may not fall by more than this
MAX_DETECTOR_DROP = 0.05   # AI-flagged or human-passed rate may not fall by more than this


def load_texts() -> tuple[dict[str, str], dict[str, str]]:
    """Return (ai_texts, human_texts) keyed by name."""
    ai = dict(AI_SAMPLES)
    human = {**HUMAN_SAMPLES, **HUMAN_FORMAL_SAMPLES}
    if PRIVATE_DIR.is_dir():
        for path in sorted(PRIVATE_DIR.glob("*.txt")):
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            (human if path.stem.startswith("human_") else ai)[f"private/{path.stem}"] = text
    return ai, human


def detector_report(ai: dict[str, str], human: dict[str, str]) -> dict:
    rows = {}
    for label, texts in (("ai", ai), ("human", human)):
        for name, text in texts.items():
            rows[name] = {"label": label, "score": overall_score(text)}
    ai_scores = [r["score"] for r in rows.values() if r["label"] == "ai"]
    human_scores = [r["score"] for r in rows.values() if r["label"] == "human"]
    return {
        "rows": rows,
        "ai_flagged_rate": sum(s >= DETECTOR_THRESHOLD for s in ai_scores) / max(len(ai_scores), 1),
        "human_passed_rate": sum(s < DETECTOR_THRESHOLD for s in human_scores) / max(len(human_scores), 1),
    }


async def humanize_report(ai: dict[str, str], combos: list[tuple[str, str]], limit: int | None) -> dict:
    names = sorted(ai)[:limit] if limit else sorted(ai)
    rows = []
    for tone, strength in combos:
        for name in names:
            started = time.monotonic()
            try:
                output, notes, before, after, usage = await humanize_until_clear(
                    ai[name],
                    tone,
                    strength,
                    analyze=lambda t, background=False: asyncio.to_thread(analyze_text, t, None, background),
                    quick_score=lambda t, background=False: asyncio.to_thread(overall_score, t, None, background),
                )
            except Exception as exc:  # one failing text must not hide the others
                rows.append({"name": name, "tone": tone, "strength": strength, "error": str(exc)[:200]})
                print(f"  {name:32} {tone}:{strength}  ERROR {exc}")
                continue
            row = {
                "name": name,
                "tone": tone,
                "strength": strength,
                "before": before.overall_score,
                "after": after.overall_score,
                "seconds": round(time.monotonic() - started, 1),
                "tokens_in": usage.tokens_in,
                "tokens_out": usage.tokens_out,
                "tokens_cached": usage.tokens_cached,
                "output": output,  # kept so a poor score can be read, not just counted (results/ is git-ignored)
                "notes": notes,
            }
            rows.append(row)
            print(
                f"  {name:32} {tone}:{strength:6} {row['before']:5.1f} -> {row['after']:5.1f}"
                f"  {row['seconds']:5.1f}s  {usage.tokens_in}+{usage.tokens_out} tok ({usage.tokens_cached} cached)"
            )
    return {"rows": rows, **summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    done = [r for r in rows if "after" in r]
    if not done:
        return {"count": 0, "errors": len(rows)}
    after = [r["after"] for r in done]
    return {
        "count": len(done),
        "errors": len(rows) - len(done),
        "median_before": statistics.median(r["before"] for r in done),
        "median_after": statistics.median(after),
        "worst_after": max(after),
        "pass_rate": sum(a < PASS_SCORE for a in after) / len(after),
        "median_seconds": statistics.median(r["seconds"] for r in done),
        "tokens_per_text": round(sum(r["tokens_in"] + r["tokens_out"] for r in done) / len(done)),
        "cached_share": round(sum(r.get("tokens_cached", 0) for r in done) / max(sum(r["tokens_in"] for r in done), 1), 2),
    }


def compare(current: dict, baseline: dict) -> list[str]:
    """Return a list of regressions (empty when the run is at least as good as the baseline)."""
    problems = []
    det, base_det = current.get("detector"), baseline.get("detector")
    if det and base_det:
        for key, label in (("ai_flagged_rate", "AI texts flagged"), ("human_passed_rate", "human texts passed")):
            if det[key] < base_det[key] - MAX_DETECTOR_DROP:
                problems.append(f"Detector: {label} fell from {base_det[key]:.0%} to {det[key]:.0%}")
    hum, base_hum = current.get("humanizer"), baseline.get("humanizer")
    if hum and base_hum and hum.get("count") and base_hum.get("count"):
        if hum["median_after"] > base_hum["median_after"] + MAX_MEDIAN_RISE:
            problems.append(f"Humanizer: median score rose from {base_hum['median_after']:.1f} to {hum['median_after']:.1f}")
        if hum["pass_rate"] < base_hum["pass_rate"] - MAX_PASS_RATE_DROP:
            problems.append(f"Humanizer: texts under {PASS_SCORE:.0f}% fell from {base_hum['pass_rate']:.0%} to {hum['pass_rate']:.0%}")
    return problems


def parse_combos(value: str) -> list[tuple[str, str]]:
    combos = []
    for part in value.split(","):
        tone, _, strength = part.strip().partition(":")
        if tone not in {"natural", "casual", "professional", "academic"} or strength not in {"light", "medium", "strong"}:
            raise SystemExit(f"Bad combo '{part}': use tone:strength, e.g. natural:medium")
        combos.append((tone, strength))
    return combos


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector-only", action="store_true", help="skip the humanizer (needs no API key)")
    parser.add_argument("--combos", default="natural:medium", help="comma-separated tone:strength pairs to humanize with")
    parser.add_argument("--limit", type=int, help="humanize only the first N AI texts")
    parser.add_argument("--save", action="store_true", help="write the run to benchmarks/results/")
    parser.add_argument("--baseline", type=Path, help="compare with an earlier run; exit 1 on a regression")
    args = parser.parse_args()

    detector._ensure_ready()  # loads the model here (this is a script, not the server)
    ai, human = load_texts()
    print(f"{len(ai)} AI texts, {len(human)} human texts")
    result: dict = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "detector_model": get_settings().hf_detector_model}

    print("\nDetector")
    result["detector"] = det = detector_report(ai, human)
    for name, row in sorted(det["rows"].items(), key=lambda kv: (kv[1]["label"], kv[0])):
        print(f"  {row['label']:5} {row['score']:5.1f}  {name}")
    print(f"  AI flagged (>= {DETECTOR_THRESHOLD:.0f}): {det['ai_flagged_rate']:.0%}   human passed: {det['human_passed_rate']:.0%}")

    if not args.detector_only:
        if not is_humanizer_enabled():
            raise SystemExit("The humanizer is not configured (no API key); use --detector-only.")
        print("\nHumanizer")
        result["humanizer"] = hum = asyncio.run(humanize_report(ai, parse_combos(args.combos), args.limit))
        if hum.get("count"):
            print(
                f"  {hum['count']} texts: median {hum['median_before']:.1f} -> {hum['median_after']:.1f}, "
                f"worst {hum['worst_after']:.1f}, {hum['pass_rate']:.0%} under {PASS_SCORE:.0f}%, "
                f"median {hum['median_seconds']}s, ~{hum['tokens_per_text']} tokens per text, {hum['cached_share']:.0%} of input cached"
            )

    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved {path}  (copy it to benchmarks/results/baseline.json to make it the reference)")

    if args.baseline:
        problems = compare(result, json.loads(args.baseline.read_text(encoding="utf-8")))
        print("\nRegressions vs baseline:" if problems else "\nNo regressions vs baseline.")
        for problem in problems:
            print(f"  - {problem}")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
