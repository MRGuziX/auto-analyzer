import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from auto_analyzer.tune import _unpack, main, tune


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def example_run(root):
    """Two realistic failure modes, with scores that the actual Unitxt evaluator can reproduce."""
    settings = {
        "generation": dict(model_id="test-chat", temperature=0.2, max_completion_tokens=512,
                           system_message_text="Use evidence.", user_message_text="{question}",
                           context_template_text="{document}"),
        "retrieval": dict(number_of_chunks=2, method="simple"),
        "embedding": dict(model_id="test-embedding", embedding_params={"embedding_dimension": 10}),
        "store_binding": dict(provider_type="milvus", collection_name="test_collection"),
        "agentic": dict(enable_context_compression=True),
    }
    config = dict(template_id="agentic_rag", vector_store=settings["store_binding"],
                  generation=dict(model_id="test-chat", temperature=0.2, max_completion_tokens=512),
                  embedding=dict(model_id="test-embedding", dimension=10), retrieval=settings["retrieval"],
                  prompts=dict(system_message="Use evidence.", user_message_template="{question}",
                               context_template="{document}"), agentic=settings["agentic"])
    names = ("answer_correctness", "faithfulness", "context_correctness", "overall_score")
    metrics = [dict(name=n, evaluator="custom" if n == "overall_score" else "unitxt") for n in names]
    aggregate = [dict(m, scores={"mean": s}, optimization_metric=m["name"] == "overall_score")
                 for m, s in zip(metrics, [0., 1., 0.5, 0.5])]
    bench, answers = [], []
    for i, (q, ref, answer, evidence) in enumerate([
        ("What does the tool capture?", "traces", "logs", "logs"),
        ("Which storage format is supported?", "parquet", "csv", "csv parquet"),
    ]):
        bench.append(dict(question=q, correct_answers=[ref], correct_answer_document_keys=["doc"]))
        answers.append(dict(question=q, correct_answers=[ref], answer=answer,
                            answer_contexts=[dict(text=evidence, document_key="doc" if i else "other")],
                            metrics=[dict(m, score=s) for m, s in zip(metrics, [0., 1., float(i), (0.3333, 0.6667)[i]])]))
    task = root / "rag-templates-optimization/id"
    pattern = dict(name="Winner", template_id="agentic_rag", evaluation={"metrics": aggregate}, settings=settings)
    put(task / "rag_patterns/Winner/pattern.json", pattern)
    put(task / "rag_patterns/Winner/evaluation_results.json", answers)
    put(root / "documents-discovery/id/test_data", bench)
    put(root / "documents-discovery/id/discovered_documents/documents_descriptor.json",
        dict(documents=[{"key": "doc"}, {"key": "other"}]))
    put(root / "search-space-preparation/id/search_space_report", dict(number_of_chunks=[2, 4]))
    put(root.parent / "pool.json", [*bench, dict(bench[1], question="Validation question?")])
    kit = task / "starter_kit/starter_kit.zip"
    kit.parent.mkdir()
    with ZipFile(kit, "w") as z:
        z.writestr("starter_kit/README.md", "# Agentic RAG Starter Kit: `Winner`")
        z.writestr("starter_kit/agent_config.json", json.dumps(config))
    return kit, config


def test_local_plan_reads_dotenv_and_skips_model(tmp_path):
    root = tmp_path / "artifacts"
    example_run(root)
    env = tmp_path / ".env"
    env.write_text(f"ANALYZER_ARTIFACTS={root}\nANALYZER_OUTPUT={tmp_path}/results\n")
    assert main(["--env-file", str(env), "--plan-only"]) == 0
    report = json.loads(next((tmp_path / "results").glob("*/report.json")).read_text())
    changes = report["plan"]["changes"]
    assert list(changes) == ["retrieval", "prompt"]
    assert changes["retrieval"]["new"] == 4
    assert changes["prompt"]["new"].startswith("Use evidence.\n")
    assert not list((tmp_path / "results").rglob("*.zip"))


def test_controlled_trial_records_only_the_tested_instruction(tmp_path):
    from auto_analyzer.artifacts import load_bundle
    from auto_analyzer.tuning import COMPLETENESS_PROMPT, make_plan, read_kit, select_winner

    root = tmp_path / "run"
    example_run(root)
    output = tmp_path / "reports"
    assert main(["--trial", "answer-completeness", "--plan-only", "--artifacts", str(root),
                 "--output", str(output)]) == 0
    report_file = next(output.glob("*/report.json"))
    report = json.loads(report_file.read_text())
    assert list(report["plan"]["changes"]) == ["answer-completeness"]
    change = report["plan"]["changes"]["answer-completeness"]
    assert change["field"] == "prompts.system_message"
    assert change["new"] == change["old"] + "\n\n" + COMPLETENESS_PROMPT
    assert COMPLETENESS_PROMPT in report_file.with_suffix(".md").read_text()
    with pytest.raises(SystemExit):
        main(["--trial", "answer-completeness", "--autonomous"])
    bundle = load_bundle(root)
    facts, winner = select_winner(bundle)
    _, config = read_kit(bundle, winner)
    config["prompts"]["system_message"] = change["new"]
    with pytest.raises(ValueError, match="already contains"):
        make_plan(bundle, facts, winner, config, "answer-completeness")


@pytest.mark.parametrize("scenario", ["adjacent", "heading", "duplicate", "already-retrieved",
                                       "missing-export", "ambiguous-export"])
def test_offline_docling_passage_boundary(tmp_path, scenario):
    root = tmp_path / "run"
    example_run(root)
    answers = next(root.rglob("evaluation_results.json"))
    rows = json.loads(answers.read_text())
    passage = rows[0]["answer_contexts"][0]
    passage["text"] = "Context header\n\nThis tool captures:"
    continuation = "traces, events and logs"
    if scenario == "already-retrieved":
        rows[0]["answer_contexts"].append(dict(text=continuation, document_key="other"))
    put(answers, rows)
    blocks = [("text", "This tool captures:"), ("code", continuation)]
    if scenario == "duplicate":
        blocks.append(blocks[0])
    texts = [dict(self_ref=f"#/texts/{i}", parent={"$ref": "#/body"}, label=label, text=text)
             for i, (label, text) in enumerate(blocks)]
    children = [{"$ref": b["self_ref"]} for b in texts]
    if scenario == "heading":
        texts.append(dict(self_ref="#/texts/2", parent={"$ref": "#/body"}, label="section_header", text="New topic"))
        children.insert(1, {"$ref": "#/texts/2"})
    doc = dict(schema_name="DoclingDocument", body={"children": children}, texts=texts)
    if scenario != "missing-export":
        put(root / "text-extraction/id/extracted_text/other.json", doc)
    if scenario == "ambiguous-export":
        put(root / "text-extraction/second/extracted_text/other.json", doc)
    report = tune(root, tmp_path / "out", {}, plan_only=True)
    boundaries = report["plan"]["passage_boundaries"]
    assert boundaries["eligible_passages"] == 1
    if scenario == "adjacent":
        hit, = boundaries["matches"]
        assert hit["preview"] == continuation
        assert hit["next_ref"] == "#/texts/1" and hit["document_key"] == "other"
        assert hit["source"].endswith("extracted_text/other.json") and len(hit["sha256"]) == 64
    else:
        assert boundaries["matches"] == []
    if scenario in {"missing-export", "ambiguous-export"}:
        assert boundaries["unavailable_documents"] == ["other"]


@pytest.mark.parametrize(("holdout_delta", "selection", "filename", "trial"), [
    (1, "retrieval", "starter_kit.zip", None), (0, "original", "starter_kit.zip", None),
    (None, "retrieval", "provisional-starter_kit.zip", None),
    (1, "answer-completeness", "starter_kit.zip", "answer-completeness"),
])
def test_selection_and_delivered_kit(tmp_path, holdout_delta, selection, filename, trial):
    root = tmp_path / "run"
    archive, config = example_run(root)
    calls = []

    def runner(kit, temp, env):
        def run(rows, config_file):
            if config_file is None:
                raw = json.loads(next(root.rglob("evaluation_results.json")).read_text())
                return {"means": dict(answer_correctness=0, context_correctness=0.5, faithfulness=1, overall_score=0.5),
                        "cases": [dict(row, scores={m["name"]: m["score"] for m in r["metrics"]})
                                  for r, row in zip(raw, rows)]}
            name = config_file.stem
            fresh = rows[0]["question"] == "Validation question?"
            calls.append((name, fresh))
            score = 0.5 if name == "original" else (
                0.5 + 0.1 * holdout_delta if fresh else {"prompt": 0.6, "retrieval": 0.8, "answer-completeness": 0.7}[name])
            return {"means": {"overall_score": score},
                    "cases": [dict(row, scores={"overall_score": score}) for row in rows]}
        return run

    values = dict(MILVUS_URI="test", MAAS_BASE_URL="test")
    if holdout_delta is not None:
        values["ANALYZER_VALIDATION_BENCHMARK"] = str(tmp_path / "pool.json")
    report = tune(root, tmp_path / "reports", values, runner_factory=runner, trial=trial)
    assert (report["selected"], report["kit"]) == (selection, filename)
    wanted = ["original", trial] if trial else ["original", "retrieval", "prompt"]
    assert calls == [(name, False) for name in wanted] + (
        [("original", True), (trial or "retrieval", True)] if holdout_delta is not None else [])
    output = next((tmp_path / "reports").rglob(filename))
    if selection == "original":
        assert output.read_bytes() == archive.read_bytes()
    else:
        with ZipFile(output) as kit:
            changed = json.loads(kit.read("starter_kit/agent_config.json"))
            if trial:
                assert changed["prompts"]["system_message"] == report["trials"][0]["change"]["new"]
                changed["prompts"]["system_message"] = config["prompts"]["system_message"]
            else:
                assert changed["retrieval"]["number_of_chunks"] == 4
                changed["retrieval"]["number_of_chunks"] = 2
            assert changed == config


def test_archive_paths_and_failed_run_do_not_publish_kit(tmp_path):
    root = tmp_path / "run"
    archive, _ = example_run(root)
    with pytest.raises(ValueError, match="MILVUS_URI"):
        tune(root, tmp_path / "out", {"MAAS_BASE_URL": "test"})
    assert not list((tmp_path / "out").rglob("*.zip"))
    assert "Stopped" in next((tmp_path / "out").rglob("report.md")).read_text()
    with ZipFile(archive, "a") as kit:
        kit.writestr("starter_kit/../outside", "data")
    with pytest.raises(ValueError, match="Unexpected member"):
        _unpack(archive, tmp_path / "unpack")


@pytest.mark.parametrize("stop_first", [False, True])
def test_optimizer_uses_development_feedback_and_keeps_validation_separate(tmp_path, stop_first):
    from auto_analyzer.optimizer import validate_action

    root = tmp_path / "run"
    example_run(root)
    original_rows = json.loads(next(root.rglob("evaluation_results.json")).read_text())
    decisions = []

    def runner(kit, temp, values):
        def evaluate(rows, path):
            if path is None:
                cases = [dict(row, scores={m["name"]: m["score"] for m in saved["metrics"]})
                         for row, saved in zip(rows, original_rows, strict=True)]
                return {"means": dict(overall_score=.5, answer_correctness=0, faithfulness=1, context_correctness=.5),
                        "cases": cases}
            validation = rows[0]["question"] == "Validation question?"
            scores = {"original": .5, "trial-1": .4, "trial-2": .45 if validation else .7}
            score = scores[path.stem]
            return {"means": {"overall_score": score},
                    "cases": [dict(row, scores={"overall_score": score}) for row in rows]}
        return evaluate

    def decide(config, depths, plan, baseline, results, history, values):
        decisions.append(len(history))
        if stop_first:
            action = dict(action="stop", value=None, reason="Evidence does not justify a change")
        elif not history:
            assert not results
            action = dict(action="retrieval", value=4, reason="Test wider retrieval")
        elif len(history) == 1:
            assert results["development-trial-1"]["delta"]["overall_score"] == -.1
            assert set(results) == {"development-trial-1"}
            action = dict(action="prompt", value="Use the evidence to answer each part.", reason="Address omissions")
        else:
            assert set(results) == {"development-trial-1", "development-trial-2"}
            action = dict(action="stop", value=None, reason="Advance the development winner to validation")
        return validate_action(action, config, depths, history)

    report = tune(root, tmp_path / "out", {"MILVUS_URI": "local", "MAAS_BASE_URL": "local",
                  "ANALYZER_VALIDATION_BENCHMARK": str(tmp_path / "pool.json")}, runner_factory=runner, decide=decide)
    out = next((tmp_path / "out").iterdir())
    board = json.loads((out / "leaderboard.json").read_text())
    assert report["selected"] == "original" and board["selected"] == "Winner"
    assert board["fresh_parent"] == {"overall_score": .5}
    if stop_first:
        assert decisions == [0]
        assert report["stop_reason"]
        assert [r["origin"] for r in board["patterns"]] == ["exported"]
    else:
        assert decisions == [0, 1, 2]
        assert [r["pattern"] for r in board["patterns"]] == ["trial-2", "Winner", "trial-1"]
        assert board["validation"]["validation-trial-2"]["delta"]["overall_score"] == -.05
        for row in board["patterns"]:
            if row["origin"] == "generated":
                assert (out / row["config"]).is_file()
                assert row["parent"] == "Winner"


def test_optimizer_rejects_repeats_and_unsupported_edits():
    from auto_analyzer.optimizer import validate_action

    cfg = {"retrieval": {"number_of_chunks": 2}, "prompts": {"system_message": "Use evidence."}}
    supported = dict(action="retrieval", value=4, reason="Test a larger cutoff")
    change = validate_action(supported, cfg, [2, 4], [])
    for invalid in (dict(supported, value=True), dict(supported, value=99), dict(supported, value=2),
                    dict(supported, action="shell"), dict(supported, reason="")):
        with pytest.raises(ValueError):
            validate_action(invalid, cfg, [2, 4], [])
    with pytest.raises(ValueError, match="untested"):
        validate_action(supported, cfg, [2, 4], [change])


def test_missing_index_stops_before_kit_constructs_its_vector_store(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from auto_analyzer.trial_runtime import MissingMilvusCollection, _agent

    events = []
    client = SimpleNamespace(has_collection=lambda name, timeout: events.append(name) or False,
                             close=lambda: events.append("closed"))
    monkeypatch.setitem(sys.modules, "pymilvus", SimpleNamespace(MilvusClient=lambda **kwargs: client))
    monkeypatch.setitem(sys.modules, "agentic_rag.agent", SimpleNamespace(create_rag=lambda: events.append("created")))
    monkeypatch.setenv("MILVUS_URI", "https://index.test")
    monkeypatch.setenv("AGENT_CONFIG_B64", "previous")
    cfg = tmp_path / "agent_config.json"
    put(cfg, dict(vector_store={"provider_type": "milvus", "collection_name": "missing"}))
    with pytest.raises(MissingMilvusCollection):
        _agent(cfg)
    assert events == ["missing", "closed"]
    assert __import__("os").environ["AGENT_CONFIG_B64"] == "previous"


def test_proposer_retries_invalid_json_and_sends_only_diagnostic_counts(monkeypatch):
    from contextlib import nullcontext
    from auto_analyzer import optimizer

    calls = []
    def chat(client, settings, messages, max_tokens):
        calls.append(list(messages))
        raw = "invalid" if len(calls) == 1 else json.dumps({"action": "stop", "value": None, "reason": "Done"})
        return {}, {"message": {"content": raw}}

    monkeypatch.setattr(optimizer, "_client", lambda settings: nullcontext(None))
    monkeypatch.setattr(optimizer, "_post_chat", chat)
    decision = optimizer.propose(
        {"generation": {"model_id": "test"}, "retrieval": {"number_of_chunks": 2},
         "prompts": {"system_message": "Use evidence."}}, [2, 4],
        {"objective": "overall_score", "evidence": [{"question": "private question", "answer_correctness": .4,
         "context_correctness": 1., "present": ["private term"], "absent": [], "follow_up_searches": 1}]},
        {"means": {"overall_score": .5}}, {}, [], {"MAAS_BASE_URL": "https://example.test", "MAAS_API_KEY": "key"})
    assert decision["action"] == "stop" and len(calls) == 2
    state = json.loads(calls[0][1]["content"])
    assert state["offered_depths"] == [4]
    assert state["weak_cases"][0]["missing_terms_in_passages"] == 1
    assert "private" not in calls[0][1]["content"]

def test_tied_scores_replay_the_producers_rank_one_kit(tmp_path):
    import shutil
    from auto_analyzer.artifacts import load_bundle
    from auto_analyzer.tuning import read_kit, select_winner

    root = tmp_path / "run"
    kit, _ = example_run(root)
    winner = kit.parents[1] / "rag_patterns/Winner"
    other = winner.with_name("AlphabeticallyFirst")
    shutil.copytree(winner, other)
    for rank, path in enumerate((winner, other), 1):
        pattern = path / "pattern.json"
        put(pattern, dict(json.loads(pattern.read_text()), rank=rank, name=path.name))
    bundle = load_bundle(root)
    _, selected = select_winner(bundle)
    assert read_kit(bundle, selected)[0] == kit
