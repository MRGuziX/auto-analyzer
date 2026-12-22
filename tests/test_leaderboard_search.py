import json
from pathlib import Path
from contextlib import nullcontext
from zipfile import ZipFile

import pytest

from auto_analyzer import optimizer, ragas_report
from auto_analyzer.artifacts import load_bundle
from auto_analyzer.diagnostics import compute_facts
from auto_analyzer.tune import tune
from components.optimizer.kfp_artifacts import publish_results
from test_milvus_trials import layout_run
from test_tune import put


@pytest.mark.parametrize("validation_score,replay_faithfulness,expected", [
    (.8, .9, "promoted"), (.55, .9, "original"), (.8, .8, "original"),
])
@pytest.mark.usefixtures("offline_ragas")
def test_optimizer_can_switch_parents_and_publish_the_actual_measured_kit(tmp_path, monkeypatch,
                                                                        validation_score, replay_faithfulness, expected):
    root = tmp_path / "run"
    paths, original, _ = layout_run(root)
    path = paths / "Donor/pattern.json"
    pattern = json.loads(path.read_text())
    settings = pattern["settings"]
    settings["retrieval"].update(search_mode="vector")
    del settings["retrieval"]["ranker_alpha"], settings["retrieval"]["ranker_strategy"]
    settings["generation"].update(model_id="donor-chat", system_message_text="Donor instructions")
    settings["agentic"]["enable_context_compression"] = False
    put(path, pattern)
    with ZipFile(original, "a") as kit:
        kit.writestr("starter_kit/values.yaml", 'nameOverride: "Winner"\n')
    archived = json.loads((paths / "Donor/evaluation_results.json").read_text())
    calls = []
    decisions = [
        dict(parent="Missing", action="retrieval", value=4, reason="Unknown parent"),
        dict(parent="Donor", action="retrieval", value=4, preserve_metric="faithfulness", reason="Try greater depth without losing grounding"),
        dict(parent="Winner", action="retrieval", value=4, reason="Compare the incumbent's weighted retrieval"),
        dict(parent=None, action="stop", value=None, reason="Advance the best measured result"),
    ]

    def chat(client, settings, messages, max_tokens):
        state = json.loads(messages[1]["content"])
        assert [row["pattern"] for row in state["leaderboard"]] == ["Winner", "Donor"]
        diagnosis = state["ragas_report"]
        assert {(s["candidate"], s["metric"]) for s in diagnosis["summaries"]} == {
            (p, m) for p in ("Winner", "Donor") for m in ("faithfulness", "context_recall")}
        assert diagnosis["patterns_without_samples"] == []
        assert len(diagnosis["diagnostics"]) >= 2
        assert "hybrid-weight" in state["options"]["Winner"]["offered_milvus_actions"]
        assert "hybrid-weight" not in state["options"]["Donor"]["offered_milvus_actions"]
        assert state["secondary_metrics"] == ["faithfulness"]
        assert "Which storage format" not in messages[1]["content"]
        if state["measured_trials"]:
            assert state["measured_trials"][0]["parent"] == "Donor"
            assert state["fresh_parent_scores"]["Donor"]["overall_score"] == .4
        return {}, {"message": {"content": json.dumps(decisions.pop(0))}}

    monkeypatch.setattr(optimizer, "_client", lambda settings: nullcontext(None))
    monkeypatch.setattr(optimizer, "_post_chat", chat)

    def runner(kit, temp, env):
        def evaluate(rows, path):
            if path is None:
                return {"means": dict(overall_score=.5, context_correctness=.5, faithfulness=1., answer_correctness=0.),
                        "cases": [dict(row, scores={m["name"]: m["score"] for m in record["metrics"]})
                                  for row, record in zip(rows, archived, strict=True)]}
            config = json.loads(path.read_text())
            name = config["generation"]["model_id"]
            changed = config["retrieval"]["number_of_chunks"] == 4
            is_validation = (name, changed, False) in calls
            calls.append((name, changed, is_validation))
            if name == "donor-chat":
                assert config["vector_store"]["collection_name"] == "other"
                assert config["prompts"]["system_message"] == "Donor instructions"
                assert config["agentic"]["enable_context_compression"] is False
                assert config["retrieval"]["ranker_alpha"] is None
                score = (validation_score if is_validation else .75) if changed else .4
            else:
                score = .65 if changed else .6
            scores = {"overall_score": score, "faithfulness": replay_faithfulness if changed and is_validation else .9}
            return {"means": scores, "cases": [dict(row, scores=scores) for row in rows]}
        return evaluate

    values = dict(MILVUS_URI="local", MAAS_BASE_URL="https://example.test", MAAS_API_KEY="test")
    bundle = load_bundle(root)
    diagnosis = tmp_path / "upstream"
    ragas_report.diagnose(bundle, compute_facts(bundle), values, diagnosis)
    transferred = tmp_path / "ragas-report.zip"
    with ZipFile(transferred, "w") as zipped:
        for name in ragas_report.REPORT_FILES:
            zipped.write(diagnosis / name, name)
    monkeypatch.setattr(ragas_report, "diagnose", lambda *args: pytest.fail("Repeated Ragas inside the sandbox"))
    report = tune(root, tmp_path / "out", values, runner_factory=runner, decide=optimizer.propose,
                  diagnosis_archive=transferred)
    assert not decisions
    assert [t["parent"] for t in report["trials"]] == ["Donor", "Winner"]
    assert report["comparisons"]["development-trial-1"]["delta"]["overall_score"] == .35
    assert calls.count(("donor-chat", False, False)) == 1
    folder = next((tmp_path / "out").iterdir())
    assert (folder / report["ragas_report"]).is_file()
    assert "Independent Ragas evaluation" in (folder / "diagnosis/ragas-report.md").read_text()
    board = json.loads((folder / "leaderboard.json").read_text())
    assert {p["pattern"]: p["parent"] for p in board["patterns"] if p["origin"] == "generated"} == {
        "trial-1": "Donor", "trial-2": "Winner"}
    assert report["plan"]["pattern"] == ("Donor" if expected == "promoted" else "Winner")
    assert report["trials"][0]["change"]["preserve_metric"] == "faithfulness"
    assert report["comparisons"]["validation-trial-1"]["baseline"]["overall_score"] == .4
    assert report["validation_vs_experiment_winner"]["baseline"]["overall_score"] == .6
    if replay_faithfulness < .9:
        assert "faithfulness" in report["comparisons"]["validation-trial-1"]["rejection_reason"]
    if expected == "original":
        assert report["selected"] == "original"
    else:
        assert report["selected_parent"] == "Donor"
        with ZipFile(folder / report["kit"]) as kit:
            assert "Donor" in kit.read("starter_kit/README.md").decode().splitlines()[0]
            assert 'nameOverride: "Donor"' in kit.read("starter_kit/values.yaml").decode()
            cfg = json.loads(kit.read("starter_kit/agent_config.json"))
            assert cfg == json.loads((folder / "patterns/trial-1/agent_config.json").read_text())
    # Exercise the KFP artifact boundary, including fallback to the original winner.
    with ZipFile(tmp_path / "results.zip", "w") as pack:
        for member in ("report.json", report["kit"], "leaderboard.html"):
            pack.write(folder / member, "tune-test/" + member)
    output = tmp_path / "published/kit.zip"
    publish_results(tmp_path / "results.zip", original, output, tmp_path / "leaderboard")
    assert output.read_bytes() == ((folder / report["kit"]) if expected == "promoted" else original).read_bytes()


def test_unsupported_row_remains_visible_on_the_agent_leaderboard(tmp_path):
    root = tmp_path / "run"
    paths, _, _ = layout_run(root)
    path = paths / "Donor/pattern.json"
    data = json.loads(path.read_text())
    data["template_id"] = "other-runtime"
    put(path, data)
    report = tune(root, tmp_path / "out", {}, plan_only=True)
    assert [row["pattern"] for row in report["leaderboard"]] == ["Winner", "Donor"]
    assert "Incompatible" in report["leaderboard"][1]["unavailable"]

@pytest.mark.usefixtures("offline_ragas")
def test_rebuilding_a_lower_ranked_parent_uses_its_own_index_recipe(tmp_path):
    root = tmp_path / "run"
    paths, _, _ = layout_run(root)
    path = paths / "Donor/pattern.json"
    data = json.loads(path.read_text())
    data["settings"]["chunking"]["chunk_overlap"] = 48
    data["indexing"]["pipeline_spec"]["parameters"]["chunk_overlap"] = 48
    put(path, data)
    for key in ("doc", "other"):
        put(root / f"text-extraction/id/extracted_text/{key}.json", {"name": key})
    saved = json.loads((paths / "Winner/evaluation_results.json").read_text())
    builds = []

    def decide(cfg, depths, plan, baseline, comparisons, history, values):
        options = plan["parent_options"]
        if history:
            assert all("rebuild-chunks" not in menu["agent_tools"] for _, menu in options.values())
            return {"action": "stop", "reason": "Enough evidence"}
        cfg, menu = options["Donor"]
        change = optimizer.validate_action(dict(action="rebuild-chunks", value=512, reason="Test wider chunks"),
                                           cfg, depths, [], menu["milvus_layouts"], menu["agent_tools"])
        return dict(change, parent="Donor")

    def runner(kit, temp, env):
        def run(rows, path, *, index_job=None):
            if index_job:
                assert index_job["operation"] == "build"
                assert json.loads(Path(index_job["parent"]).read_text())["vector_store"]["collection_name"] == "other"
                assert index_job["layout"]["chunk_overlap"] == 96
                builds.append(index_job["layout"]["collection_name"])
                return {"chunks": 2}
            if path is None:
                return {"means": dict(overall_score=.5, context_correctness=.5, faithfulness=1., answer_correctness=0.),
                        "cases": [dict(row, scores={m["name"]: m["score"] for m in record["metrics"]})
                                  for row, record in zip(rows, saved, strict=True)]}
            config = json.loads(path.read_text())
            score = .8 if "rebuilt_layout" in config["vector_store"] else .5
            return {"means": {"overall_score": score}, "cases": [dict(row, scores={"overall_score": score}) for row in rows]}
        return run
    report = tune(root, tmp_path / "out", dict(MILVUS_URI="test", MAAS_BASE_URL="https://example.test"), runner_factory=runner, decide=decide)
    assert report["selected_parent"] == "Donor" and report["kit"] == "starter_kit.zip"
    assert builds == [report["trials"][0]["change"]["new"]["collection_name"]]
