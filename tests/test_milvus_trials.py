from copy import deepcopy
import json
import shutil
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from auto_analyzer.artifacts import load_bundle
from auto_analyzer.milvus_trials import compatible_layouts, offered_actions
from auto_analyzer.optimizer import MAX_TRIALS, validate_action
from auto_analyzer.trial_runtime import UnavailableLayout, _check_layout
from auto_analyzer.tune import tune
from test_tune import example_run, put


def layout_run(root):
    archive, config = example_run(root)
    paths = archive.parents[1] / "rag_patterns"
    shutil.copytree(paths / "Winner", paths / "Donor")
    for rank, name, collection, size in [(1, "Winner", "test_collection", 512), (2, "Donor", "other", 256)]:
        path = paths / name / "pattern.json"
        data = json.loads(path.read_text())
        settings = data["settings"]
        settings["store_binding"]["collection_name"] = collection
        settings["chunking"] = dict(method="recursive", chunk_size=size, chunk_overlap=32)
        settings["retrieval"].update(search_mode="hybrid", ranker_strategy="weighted", ranker_alpha=.5)
        params = dict(collection_name=collection, preset="speed", ocr_lang="en", db_secret_name="milvus",
                      input_data_secret_name="docs", input_data_bucket_name="data", input_data_keys=["corpus"],
                      embedding_model_id="test-embedding", embedding_params=settings["embedding"]["embedding_params"],
                      chunking_method="recursive", chunk_size=size, chunk_overlap=32)
        put(path, dict(data, name=name, rank=rank, indexing={"pipeline_spec": {
            "pipeline_name": "documents-indexing-pipeline", "parameters": params}}))
        if name == "Winner":
            config["retrieval"] = settings["retrieval"]
    with ZipFile(archive, "w") as kit:
        kit.writestr("starter_kit/README.md", "# Agentic RAG Starter Kit: `Winner`")
        kit.writestr("starter_kit/agent_config.json", json.dumps(config))
    return paths, archive, config


@pytest.mark.parametrize("mismatch", ["input_data_keys", "db_secret_name", "preset", "embedding_params", "chunk_size"])
def test_layout_requires_same_index_inputs_and_consistent_chunk_recipe(tmp_path, mismatch):
    paths, _, _ = layout_run(tmp_path / "run")
    path = paths / "Donor/pattern.json"
    data = json.loads(path.read_text())
    data["indexing"]["pipeline_spec"]["parameters"][mismatch] = "different"
    put(path, data)
    bundle = load_bundle(tmp_path / "run")
    winner = next(c for c in bundle.candidates if c.pattern.name == "Winner")
    assert compatible_layouts(bundle, winner) == {}


def test_optimizer_only_accepts_applicable_milvus_controls():
    cfg = {"vector_store": {"provider_type": "milvus", "collection_name": "original"},
           "retrieval": {"number_of_chunks": 5, "search_mode": "hybrid", "ranker_strategy": "rrf", "ranker_k": 60}}
    def choose(kind, value, history=()):
        return validate_action(dict(action=kind, value=value, reason="Test rank sensitivity"), cfg, [], history,
                               {"other": {}})
    assert choose("rrf-k", 20)["field"] == "retrieval.ranker_k"
    for action, value in [("rrf-k", 20.0), ("rrf-k", 60), ("hybrid-weight", .25), ("reuse-chunk-layout", "foreign")]:
        with pytest.raises(ValueError):
            choose(action, value)
    cfg["retrieval"].update(ranker_strategy="weighted", ranker_alpha=.5)
    change = choose("hybrid-weight", .25)
    assert change["old"] == .5 and change["new"] == .25
    with pytest.raises(ValueError, match="untested"):
        choose("hybrid-weight", .25, [change])
    cfg["retrieval"]["search_mode"] = "vector"
    assert set(offered_actions(cfg, {"other": {}})) == {"reuse-chunk-layout"}
    cfg["vector_store"]["provider_type"] = "pgvector"
    assert offered_actions(cfg, {"other": {}}) == {}


@pytest.mark.parametrize("missing", [None, "development", "validation"])
@pytest.mark.usefixtures("offline_ragas")
def test_trials_budget_and_borrowed_kit_through_publication(tmp_path, missing):
    root = tmp_path / "run"
    paths, archive, config = layout_run(root)
    saved = json.loads((paths / "Winner/evaluation_results.json").read_text())
    calls = []
    validation_calls = []
    def runner(kit, temp, values):
        def run(rows, path):
            if path is None:
                return {"means": dict(overall_score=.5, context_correctness=.5, faithfulness=1., answer_correctness=0.),
                        "cases": [dict(r, scores={m["name"]: m["score"] for m in s["metrics"]})
                                  for r, s in zip(rows, saved, strict=True)]}
            is_validation = path.stem in calls
            calls.append(path.stem)
            if is_validation:
                validation_calls.append(path.stem)
            candidate = json.loads(path.read_text())
            score = .5
            if candidate["vector_store"]["collection_name"] == "other":
                assert candidate["retrieval"] == config["retrieval"]
                if missing == ("validation" if is_validation else "development"):
                    raise UnavailableLayout("Borrowed collection missing")
                score = .6
            return {"means": {"overall_score": score}, "cases": [dict(r, scores={"overall_score": score}) for r in rows]}
        return run
    def choose(cfg, depths, plan, baseline, comparisons, decisions, values):
        actions = [("reuse-chunk-layout", "other"), ("hybrid-weight", .25), ("hybrid-weight", .75),
                   ("retrieval", 4), ("prompt", "Support each claim with evidence.")]
        assert plan["milvus_layouts"]["other"]["pattern"] == "Donor"
        kind, value = actions[len(decisions)]
        if missing == "development" and decisions:
            assert "missing" in decisions[0]["skipped"]
        return validate_action(dict(action=kind, value=value, reason="Test the parent"), cfg, depths, decisions,
                               plan["milvus_layouts"])
    report = tune(root, tmp_path / "out", dict(MILVUS_URI="test", MAAS_BASE_URL="https://example.test"), runner_factory=runner, decide=choose)
    assert len(report["trials"]) == MAX_TRIALS == 5 and "budget" in report["stop_reason"]
    published = next((tmp_path / "out").rglob(report["kit"]))
    assert validation_calls == ([] if missing == "development" else ["original", "trial-1"])
    if missing:
        assert report["selected"] == "original" and published.read_bytes() == archive.read_bytes()
    else:
        assert report["selected"] == "trial-1" and report["kit"] == "starter_kit.zip"
        with ZipFile(published) as kit:
            expected = deepcopy(config)
            expected["vector_store"]["collection_name"] = "other"
            assert json.loads(kit.read("starter_kit/agent_config.json")) == expected


def test_live_layout_schema_dimension_and_nonempty_collection(monkeypatch):
    types = SimpleNamespace(FLOAT_VECTOR=101, SPARSE_FLOAT_VECTOR=104, VARCHAR=21, JSON=23)
    monkeypatch.setitem(sys.modules, "pymilvus", SimpleNamespace(DataType=types))
    monkeypatch.setitem(sys.modules, "pymilvus.client.types", SimpleNamespace(LoadState=SimpleNamespace(Loaded=3)))
    fields = [dict(name=n, type=t) for n, t in [("chunk_id", 21), ("metadata", 23), ("content", 21),
                                                ("vector", 101), ("sparse", 104)]]
    fields[3]["params"] = {"dim": 1024}
    stats = {"row_count": "5"}
    load = {"state": 3}
    client = SimpleNamespace(get_load_state=lambda name, timeout: load,
                             describe_collection=lambda name, timeout: {"fields": fields},
                             get_collection_stats=lambda name, timeout: stats)
    config = {"embedding": {"dimension": 1024}, "retrieval": {"search_mode": "hybrid"}}
    _check_layout(client, "other", config)
    load["state"] = 1
    with pytest.raises(UnavailableLayout, match="loaded"):
        _check_layout(client, "other", config)
    load["state"] = 3
    stats["row_count"] = "0"
    with pytest.raises(UnavailableLayout, match="no passages"):
        _check_layout(client, "other", config)
    fields[3]["params"]["dim"] = 384
    with pytest.raises(UnavailableLayout, match="dimension"):
        _check_layout(client, "other", config)
    fields.pop()
    with pytest.raises(UnavailableLayout, match="fields"):
        _check_layout(client, "other", config)
