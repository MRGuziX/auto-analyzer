import json
from pathlib import Path
from subprocess import CompletedProcess, run
import sys
from zipfile import ZipFile

import pytest

from components.optimizer.launcher import RECEIVE_FILE, SEND_FILE, optimize


@pytest.mark.parametrize("trial,worker_exit", [("autonomous", 0), ("autonomous", 1), ("answer-completeness", 0)])
def test_sandbox_transport_and_cleanup(tmp_path, trial, worker_exit, monkeypatch):
    source = tmp_path / "source"
    (source / "auto_analyzer").mkdir(parents=True)
    (source / "auto_analyzer/tune.py").touch()
    (source / "worker.py").touch()
    files = tmp_path / "data"
    files.mkdir()
    (files / "inputs.tar.gz").touch()
    values = {"MAAS_BASE_URL": "https://models.test/v1", "MAAS_API_KEY": "private-key",
              "MILVUS_URI": "https://index.test:19530"}
    calls = []
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (files / "inputs.tar.gz").write_bytes(bytes(range(256)) * 513)
    def diagnose(args, *, cwd, env, check):
        assert not calls and cwd == source and check
        assert args[-2] == files / "inputs.tar.gz"
        assert env["MAAS_BASE_URL"] == values["MAAS_BASE_URL"]
        args[-1].write_bytes(b"measured diagnosis")
    monkeypatch.setattr("components.optimizer.launcher.subprocess.run", diagnose)

    def cli(*args, **kwargs):
        calls.append(args)
        if args[:2] == ("policy", "get"):
            return CompletedProcess(args, 0, stdout=b'{"policy":{"network_policies":{"old":{}}}}')
        if args[:2] == ("policy", "set"):
            policy = json.loads(Path(args[4]).read_text())
            assert set(policy["network_policies"]) == {"maas", "milvus"}
            assert policy["network_policies"]["milvus"]["endpoints"][0]["port"] == 19530
        if "input" in kwargs:
            assert args[-1] == trial
            assert json.loads(kwargs["input"]) == values
            return CompletedProcess(args, worker_exit)
        if RECEIVE_FILE in args:
            dest = sandbox / Path(args[-2]).name
            return run([sys.executable, "-c", RECEIVE_FILE, str(dest), args[-1]], **kwargs)
        if SEND_FILE in args:
            with ZipFile(sandbox / "results.zip", "w") as z:
                z.writestr("tune/report.json", json.dumps({"selected": "original", "kit": "starter_kit.zip",
                                                         "plan": {"pattern": "Best"},
                                                         "status": "Stopped while checking the evaluator. private-key"}))
                for item in ("leaderboard.json", "leaderboard.html", "starter_kit.zip"):
                    z.writestr("tune/" + item, "")
                if trial == "autonomous":
                    for item in ("ragas-report.json", "ragas-report.md", "facts.json"):
                        z.writestr("tune/diagnosis/" + item, "")
            return run([sys.executable, "-c", SEND_FILE, str(sandbox / "results.zip")], **kwargs)
        return CompletedProcess(args, 0)

    args = (cli, "optimizer-unique", "runtime", values, files, tmp_path, source)
    if worker_exit:
        with pytest.raises(RuntimeError, match=r"exit 1.*Stopped while checking the evaluator") as error:
            optimize(*args, trial=trial)
        assert "private-key" not in str(error.value)
    else:
        assert optimize(*args, trial=trial) == "Best"
    assert calls[-1] == ("sandbox", "delete", "optimizer-unique")
    assert all("private-key" not in str(args) for args in calls)
    assert (files / "results.zip").is_file()
    assert (sandbox / "inputs.tar.gz").read_bytes() == (files / "inputs.tar.gz").read_bytes()
    if trial == "autonomous":
        assert (sandbox / "ragas-report.zip").read_bytes() == b"measured diagnosis"


@pytest.mark.usefixtures("offline_ragas")
def test_pipeline_artifacts_feed_the_existing_tuner(tmp_path, monkeypatch, analysis_data):
    import tarfile

    from auto_analyzer import ragas_report
    from auto_analyzer.artifacts import load_bundle
    from auto_analyzer.schemas import Analysis
    from auto_analyzer.tuning import make_plan, read_kit, select_winner
    from components.optimizer.kfp_artifacts import pack_inputs
    from test_tune import example_run

    source = tmp_path / "source"
    kit, _ = example_run(source)
    (kit.parents[1] / "rag_patterns/Winner/conversations.json").write_text("[]")
    discovery = source / "documents-discovery/id"
    extraction = tmp_path / "extraction"
    extraction.mkdir()
    (extraction / "doc.json").write_text("{}")
    (extraction / "unrelated.json").write_text("{}")
    stage_map = tmp_path / "map"
    stage_map.mkdir()
    (stage_map / "component_stage_map.json").write_text('{"kfp_run_id":"run-id"}')
    archive = tmp_path / "inputs.tar.gz"
    upstream = tmp_path / "upstream/component_status"
    upstream.mkdir(parents=True)
    (upstream / "component_status.json").write_text(json.dumps({
        "component_id": "text_extraction", "stages": [{"id": "extract", "status": {"state": "completed"}}]}))
    pack_inputs(archive, patterns=kit.parents[1] / "rag_patterns", kit=kit, benchmark=discovery / "test_data",
                documents=discovery / "discovered_documents", extraction=extraction, stage_map=stage_map, statuses=[upstream, upstream],
                search=source / "search-space-preparation/id/search_space_report")
    with tarfile.open(archive) as stream:
        stream.extractall(tmp_path / "staged", filter="data")
    root = tmp_path / "staged/run"
    bundle = load_bundle(root)
    facts, winner = select_winner(bundle)
    assert bundle.run_id == "run-id"
    assert read_kit(bundle, winner)[0].read_bytes() == kit.read_bytes()
    assert (root / "text-extraction/input/extracted_text/doc.json").is_file()
    assert not list(root.rglob("unrelated.json"))
    assert (root / "documents-discovery/input/test_data").read_bytes() == (discovery / "test_data").read_bytes()

    # Exercise the launcher archive and the worker's report import using the exact staged export.
    monkeypatch.setenv("MAAS_BASE_URL", "https://judge.invalid")
    monkeypatch.setattr(ragas_report, "explain", lambda *args: (Analysis.model_validate(analysis_data), {}))
    diagnosis = tmp_path / "ragas-report.zip"
    ragas_report.main([str(archive), str(diagnosis)])
    out = tmp_path / "collected/diagnosis"
    make_plan(bundle, facts, winner, read_kit(bundle, winner)[1])
    report = ragas_report.load_diagnosis(diagnosis, bundle, out)
    assert report["analysis"] == ragas_report.agent_evidence(report)["analysis"]
    assert report["analysis"]["next_experiments"][0]["action"] == analysis_data["next_experiments"][0]["action"]
    assert "Ragas scored" in report["analysis"]["what_worked"][0]["observation"]
    assert report["upstream_stages"] == {"text_extraction": {"extract": "completed"}}
    assert len(report["ragas"]["results"]) == 2
    with ZipFile(diagnosis) as generated:
        for name in ragas_report.REPORT_FILES:
            assert generated.read(name) == (out / name).read_bytes()
    assert "## What to try next" in (out / "ragas-report.md").read_text()
    with pytest.raises(ValueError, match="different experiment"):
        ragas_report.load_diagnosis(diagnosis, load_bundle(source), tmp_path / "wrong")


@pytest.mark.parametrize(("name", "decision", "expected"), [
    ("starter_kit.zip", "original", "Parent"),
    ("starter_kit.zip", "source-passages", "source-passages"),
    ("provisional-starter_kit.zip", "source-passages", "Parent"),
])
def test_deployable_artifact_contains_the_selected_kit(tmp_path, name, decision, expected):
    from components.optimizer.kfp_artifacts import publish_results

    parent = tmp_path / "parent.zip"
    parent.write_bytes(b"original kit")
    selected = parent.read_bytes() if decision == "original" else b"candidate kit"
    output = tmp_path / "published/starter_kit.zip"
    leaderboard = tmp_path / "artifacts/leaderboard"
    result = tmp_path / "results.zip"
    with ZipFile(result, "w") as archive:
        report = dict(kit=name, selected=decision, plan=dict(pattern="Parent"))
        archive.writestr("tune/report.json", json.dumps(report))
        archive.writestr("tune/leaderboard.html", "leaderboard")
        archive.writestr("tune/" + name, selected)
    assert publish_results(result, parent, output, leaderboard) == expected
    assert output.read_bytes() == (parent.read_bytes() if expected == "Parent" else selected)
    assert leaderboard.read_text() == "leaderboard"
