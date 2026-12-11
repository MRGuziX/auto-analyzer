import json

import pytest

from auto_analyzer import holdout
from auto_analyzer.artifacts import Bundle
from auto_analyzer.improve import _holdout
from auto_analyzer.schemas import BenchmarkRow
from auto_analyzer.session_index import build_index, lookup


def test_session_index_preserves_boundaries_and_ambiguous_queries_fall_back(tmp_path):
    document = tmp_path / "agenda.md"
    document.write_text("""## Telemetry for databases
**Type:** Lab
### Abstract
Learn about telemetry exporters and measuring query latency.
### Speakers
Professor Smith teaches astronomy.
## Telemetry for storage
**Type:** Lab
### Abstract
Learn about telemetry exporters and measuring disk latency.
""")
    db = tmp_path / "sessions.sqlite"
    assert build_index(db, {"bucket/day.md": document}) == 2
    hit = lookup(db, "What does the telemetry databases lab cover?")
    assert hit.document_key == "bucket/day.md"
    assert "query latency" in hit.answer
    assert "astronomy" not in hit.context
    assert "disk latency" not in hit.context
    assert lookup(db, "What does the telemetry lab cover?") is None
    assert lookup(db, "Who speaks at the databases lab?") is None
    assert lookup(db, "What are telemetry exporters?") is None


def test_holdout_excludes_rephrased_punctuation_and_changed_labels(tmp_path):
    row = dict(question="What is A?", correct_answers=["A"], correct_answer_document_keys=["day.md"])
    bundle = Bundle(tmp_path, benchmark=[BenchmarkRow(**row)], discovered_document_keys=["day.md"])
    fresh = dict(row, question="What is B?", correct_answers=["B"])
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps([dict(row, question="WHAT is A!", correct_answers=["changed"]), fresh, fresh]))
    assert _holdout(pool, bundle) == [fresh]
    pool.write_text(json.dumps([dict(fresh, correct_answer_document_keys=["another-run/day.md"])]))
    with pytest.raises(ValueError, match="original document keys"):
        _holdout(pool, bundle)


def test_fresh_native_evaluation_calls_both_agents_with_only_the_question(tmp_path, monkeypatch):
    row = dict(question="New question?", correct_answers=["private reference"], correct_answer_document_keys=["day"])
    (tmp_path / "holdout.json").write_text(json.dumps([row]))
    replay = dict(cases=[{"question": "Old question?"}], documents_sha256={"day": "hash"}, pattern="P", run_id="R")
    (tmp_path / "replay.json").write_text(json.dumps(replay))
    calls = []

    class Agent:
        def __init__(self, config):
            self.config = config.name

        def generate(self, question):
            calls.append((self.config, question))
            return {"answer": self.config, "reference_documents": []}

    def check_pairs(before, after, routes):
        assert routes == ["native_index"]
        assert before[0]["ground_truths"] == after[0]["ground_truths"] == row["correct_answers"]
        return {}

    monkeypatch.setattr(holdout, "paired_report", check_pairs)
    assert holdout.evaluate(tmp_path, "native", Agent)["mode"] == "fresh_holdout"
    assert calls == [("baseline-agent_config.json", "New question?"), ("native-agent_config.json", "New question?")]
    (tmp_path / "holdout.json").write_text(json.dumps([dict(row, question="Old question?")]))
    with pytest.raises(ValueError, match="absent"):
        holdout.evaluate(tmp_path, "native", Agent)
