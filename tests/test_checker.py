from fastapi.testclient import TestClient

from app.main import app
from app.services import checker
from app.services.checker import analyze_text
from app.services.detector import DetectorUnavailable, detector

client = TestClient(app)

SAMPLE = (
    "Honestly, I didn't expect the deploy to work on the first try. "
    "We spent half of Tuesday chasing a weird CORS bug in local dev, and it turned out to be a missing slash! "
    "Once we fixed that, everything clicked. Short feedback loops make all the difference when you're shipping fast."
)


def _long_text(paragraphs: int, marker: str = "") -> str:
    sentence = f"The committee reviewed the budget for the new library wing {marker}and asked for revised figures. "
    return "\n".join(sentence * 6 for _ in range(paragraphs))


def test_score_comes_from_the_model(fake_detector):
    fake_detector.prob = 0.91
    result = analyze_text(SAMPLE)
    assert result.overall_score == 91.0
    assert result.verdict == "Likely AI"
    assert all(s.ai_score == 91.0 and s.label == "high" for s in result.sentences)
    assert all(s.reasons == [] for s in result.sentences)

    fake_detector.prob = 0.12
    result = analyze_text(SAMPLE)
    assert result.overall_score == 12.0
    assert result.verdict == "Likely Human"


def test_verdict_thresholds(fake_detector):
    for prob, verdict in ((0.70, "Likely AI"), (0.55, "Mixed / Edited"), (0.39, "Likely Human")):
        fake_detector.prob = prob
        assert analyze_text(SAMPLE).verdict == verdict


def test_short_text_is_scored_once_with_a_warning(fake_detector):
    short = "We shipped it on Friday. Nothing broke, which surprised everyone."
    result = analyze_text(short)
    assert len(fake_detector.calls) == 1 and fake_detector.calls[0] == [short]
    assert result.metrics.passages_scored == 1
    assert result.metrics.word_count < checker.SHORT_TEXT_WORDS
    assert any("Short texts" in w for w in result.warnings)


def test_long_text_is_split_into_passages_and_chunks_in_one_batch(fake_detector):
    text = _long_text(30)  # ~2,500 words: several 600-token chunks and many passages
    result = analyze_text(text)
    assert len(fake_detector.calls) == 1, "the model should be called once per check"
    batch = fake_detector.calls[0]
    assert 1 < result.metrics.passages_scored <= checker.MAX_PASSAGES
    assert all(len(t.split()) <= checker.CHUNK_TOKEN_BUDGET + 20 for t in batch)
    assert result.warnings == []


def test_sentences_take_their_passage_probability(fake_detector):
    human = _long_text(3)
    ai = _long_text(3, marker="AIMARK ")
    fake_detector.by_marker = {"AIMARK": 0.95}
    fake_detector.prob = 0.05
    result = analyze_text(human + "\n" + ai)
    first, last = result.sentences[0], result.sentences[-1]
    assert first.label == "low" and last.label == "high"


def test_check_endpoint_and_security_headers(fake_detector):
    fake_detector.prob = 0.8
    response = client.post("/api/check", json={"text": SAMPLE})
    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["overall_score"] == 80.0
    assert data["metrics"]["passages_scored"] == 1
    assert len(data["sentences"]) == 4


def test_check_returns_503_while_model_unavailable(monkeypatch):
    def unavailable(texts, progress=None, background=False):
        raise DetectorUnavailable("The AI detector is still starting up. Please try again in a minute.")

    monkeypatch.setattr(detector, "probabilities", unavailable)
    response = client.post("/api/check", json={"text": SAMPLE})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "30"
    assert "starting up" in response.json()["detail"]


def test_empty_and_whitespace_text_rejected():
    assert client.post("/api/check", json={"text": ""}).status_code == 422
    assert client.post("/api/check", json={"text": "   \n\t  "}).status_code == 422


def test_control_characters_sanitized():
    response = client.post("/api/check", json={"text": "Hello\x00 world\x07!"})
    assert response.status_code == 200
    assert response.json()["sentences"][0]["text"] == "Hello world!"


def test_check_stream_reports_progress_then_the_same_result_as_the_plain_endpoint():
    import json

    plain = client.post("/api/check", json={"text": SAMPLE}).json()
    response = client.post("/api/check/stream", json={"text": SAMPLE})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[0] == {"type": "progress", "stage": "analyzing"}
    scoring = [e for e in events if e.get("stage") == "scoring"]
    assert scoring and scoring[-1]["done"] == scoring[-1]["total"]
    assert events[-1]["type"] == "result"
    assert events[-1]["data"] == plain


def test_check_stream_refuses_up_front_while_the_model_is_loading(monkeypatch):
    from app.services.detector import AIDetector

    monkeypatch.setattr(AIDetector, "state", property(lambda self: "loading"))
    response = client.post("/api/check/stream", json={"text": SAMPLE})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "30"
    assert "starting up" in response.json()["detail"]


def test_overall_score_matches_the_full_analysis(fake_detector):
    from app.services.checker import overall_score

    fake_detector.by_marker = {"Alpha": 0.9, "Omega": 0.2}
    short = "Alpha " * 60
    long_text = " ".join(["Alpha " + "word " * 25 + "end." for _ in range(40)] + ["Omega " + "word " * 25 + "end." for _ in range(30)])
    for text in (short, long_text):
        assert overall_score(text) == analyze_text(text).overall_score
    assert len(analyze_text(long_text).sentences) > 50  # really exercised the multi-chunk path


def test_detector_remembers_scores_and_only_scores_new_texts(monkeypatch):
    from app.services.detector import AIDetector

    d = AIDetector()
    monkeypatch.setattr(d, "_ensure_ready", lambda: None)
    scored_batches: list[list[str]] = []

    def fake_score(texts, progress, background=False):
        scored_batches.append(list(texts))
        if progress:
            progress(len(texts), len(texts))
        return [len(t) / 100 for t in texts]

    monkeypatch.setattr(d, "_score_uncached", fake_score)
    seen = []
    assert d.probabilities(["aaaa", "bb", "aaaa"], lambda done, total: seen.append((done, total))) == [0.04, 0.02, 0.04]
    assert scored_batches == [["aaaa", "bb"]]  # the duplicate is scored once
    assert seen == [(2, 2)]
    assert d.probabilities(["bb", "ccc"]) == [0.02, 0.03]
    assert scored_batches[1] == ["ccc"]  # "bb" came from the cache
    assert d.probabilities(["aaaa", "bb", "ccc"]) == [0.04, 0.02, 0.03]
    assert len(scored_batches) == 2  # nothing left for the model
    assert all(isinstance(k, bytes) and len(k) == 32 for k in d._score_cache)  # only hashes are kept


def test_urgent_detector_work_goes_before_background_work():
    import threading
    import time

    from app.services.detector import AIDetector

    d = AIDetector()
    d._acquire(urgent=False)  # a background job holds the model for its current batch
    order: list[str] = []

    def worker(name: str, urgent: bool):
        d._acquire(urgent=urgent)
        order.append(name)
        d._release()

    background = threading.Thread(target=worker, args=("background", False))
    urgent = threading.Thread(target=worker, args=("urgent", True))
    background.start()
    time.sleep(0.1)  # the background job queued first...
    urgent.start()
    time.sleep(0.1)
    d._release()
    background.join(5)
    urgent.join(5)
    assert order == ["urgent", "background"]  # ...but the one somebody is waiting for goes first


def test_busy_detector_gives_up_with_a_friendly_error(monkeypatch):
    import pytest

    from app.services import detector as detector_module

    monkeypatch.setattr(detector_module, "BUSY_TIMEOUT_SECONDS", 0.05)
    d = detector_module.AIDetector()
    d._acquire(urgent=True)
    with pytest.raises(DetectorUnavailable, match="busy"):
        d._acquire(urgent=True)
    d._release()
    d._acquire(urgent=False)  # free again


def test_scoring_runs_in_batches_reports_progress_and_restores_order():
    import pytest

    torch = pytest.importorskip("torch")
    from app.services.detector import BATCH_SIZE, AIDetector

    d = AIDetector()
    acquired: list[bool] = []
    real_acquire = d._acquire
    d._acquire = lambda urgent: (acquired.append(urgent), real_acquire(urgent))[1]

    def tokenizer(batch, **_):
        # one number per text: its length, so the "model" can echo it back as a logit
        return {"input_ids": torch.tensor([[float(len(t))] for t in batch]), "attention_mask": torch.ones(len(batch), 1)}

    d._tokenizer = tokenizer
    d._model = lambda ids, attention_mask=None: torch.logit(ids / 100.0)  # sigmoid(logit) == len/100
    texts = ["x" * n for n in (50, 10, 40, 20, 30, 60)]  # 6 texts -> batches of 4 and 2
    seen = []
    assert BATCH_SIZE == 4
    out = d._score_uncached(texts, lambda done, total: seen.append((done, total)), background=True)
    assert [round(p, 2) for p in out] == [0.5, 0.1, 0.4, 0.2, 0.3, 0.6]  # original order restored
    assert seen == [(0, 6), (4, 6), (6, 6)]
    assert acquired == [False, False]  # background work asks for the model once per batch, not urgently
    assert d._busy is False
