import json

import auto_analyzer.__main__ as cli


def test_facts_only_needs_no_model_config_and_overwrites_previous_report(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "explain", lambda *a: (_ for _ in ()).throw(AssertionError("Unexpected model call")))
    output = tmp_path / "result"
    args = ["--artifacts", str(run_dir), "--output", str(output), "--facts-only"]
    assert cli.main(args) == 0
    report = (output / "report.json").read_text()
    assert json.loads(report)["mode"] == "facts_only"
    assert (output / "facts.json").is_file()
    assert (output / "report.md").is_file()
    (output / "report.json").write_text('{"stale": true}')
    (output / "analysis_error.json").write_text('{"stale": true}')
    assert cli.main(args) == 0
    refreshed = json.loads((output / "report.json").read_text())
    original = json.loads(report)
    refreshed.pop("created_at")
    original.pop("created_at")
    assert refreshed == original
    assert not (output / "analysis_error.json").exists()


def test_output_path_must_be_a_directory(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "explain", lambda *a: (_ for _ in ()).throw(AssertionError("Unexpected model call")))
    output = tmp_path / "result"
    output.write_text("not a directory")
    assert cli.main(["--artifacts", str(run_dir), "--output", str(output), "--facts-only"]) == 1


def test_cli_uses_env_path_defaults(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "explain", lambda *a: (_ for _ in ()).throw(AssertionError("Unexpected model call")))
    monkeypatch.delenv("ANALYZER_ARTIFACTS", raising=False)
    monkeypatch.delenv("ANALYZER_OUTPUT", raising=False)
    output = tmp_path / "env-result"
    env_file = tmp_path / "paths.env"
    env_file.write_text(f"ANALYZER_ARTIFACTS={run_dir}\nANALYZER_OUTPUT={output}\n")
    assert cli.main(["--env-file", str(env_file), "--facts-only"]) == 0
    assert json.loads((output / "report.json").read_text())["mode"] == "facts_only"


def test_cli_uses_env_analysis_mode(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "explain", lambda *a: (_ for _ in ()).throw(AssertionError("Unexpected model call")))
    monkeypatch.delenv("ANALYZER_FACTS_ONLY", raising=False)
    monkeypatch.delenv("ANALYZER_RAGAS", raising=False)
    monkeypatch.delenv("ANALYZER_RAGAS_LIMIT", raising=False)
    output = tmp_path / "mode-result"
    env_file = tmp_path / "mode.env"
    env_file.write_text(
        f"ANALYZER_ARTIFACTS={run_dir}\nANALYZER_OUTPUT={output}\n"
        "ANALYZER_FACTS_ONLY=true\nANALYZER_RAGAS=false\nANALYZER_RAGAS_LIMIT=4\n"
    )
    assert cli.main(["--env-file", str(env_file)]) == 0
    assert json.loads((output / "report.json").read_text())["mode"] == "facts_only"


def test_missing_maas_config_retains_facts_but_never_success_report(run_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("MAAS_BASE_URL", raising=False)
    env_file = tmp_path / "empty.env"
    env_file.write_text("")
    output = tmp_path / "failed-result"
    assert cli.main(["--artifacts", str(run_dir), "--output", str(output), "--env-file", str(env_file)]) == 1
    assert (output / "facts.json").is_file()
    assert (output / "analysis_error.json").is_file()
    assert not (output / "report.md").exists()
    assert not (output / "report.json").exists()


def test_cli_writes_validated_model_report(run_dir, tmp_path, monkeypatch, analysis_data, bundle_facts):
    from auto_analyzer.schemas import Analysis
    monkeypatch.setattr(cli, "load_settings", lambda _: object())
    monkeypatch.setattr(cli, "explain", lambda *args: (Analysis.model_validate(analysis_data), {"request_count": 1}))
    output = tmp_path / "model-result"
    assert cli.main(["--artifacts", str(run_dir), "--output", str(output)]) == 0
    assert json.loads((output / "report.json").read_text())["mode"] == "llm"
    assert "What to try next" in (output / "report.md").read_text()


def test_cli_writes_ragas_diagnostics_without_changing_ranking(
        run_dir, tmp_path, monkeypatch, analysis_data, bundle_facts):
    from auto_analyzer.schemas import Analysis, RagasEvaluation

    def fake_evaluate(facts, config, *, limit):
        example = facts.examples[0]
        return RagasEvaluation(
            source="opendatahub-io/ragas", version="test", model="test-model",
            metrics=["faithfulness"], sample_limit=limit, elapsed_seconds=0.1,
            results=[{
                "metric": "faithfulness", "example_id": example.id,
                "candidate": example.candidate, "score": 0.75, "reason": "synthetic",
            }],
        )

    monkeypatch.setattr(cli, "load_settings", lambda _: object())
    monkeypatch.setattr(cli, "evaluate_ragas", fake_evaluate)
    monkeypatch.setattr(cli, "explain", lambda *args: (Analysis.model_validate(analysis_data), {"request_count": 1}))
    output = tmp_path / "ragas-result"
    assert cli.main(["--artifacts", str(run_dir), "--output", str(output), "--ragas"]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["mode"] == "llm_ragas"
    assert report["ragas"]["source"] == "opendatahub-io/ragas"
    assert "Independent Ragas evaluation" in (output / "report.md").read_text()


def test_endpoint_error_retains_facts_without_success_report(run_dir, tmp_path, monkeypatch):
    import httpx
    from auto_analyzer.config import Settings
    from auto_analyzer.llm import explain

    settings = Settings(url="https://maas.example/v1/chat/completions", model="test", api_key="private-test-key")
    transport = httpx.MockTransport(lambda request: httpx.Response(503, text="private-test-key"))
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    monkeypatch.setattr(cli, "explain", lambda facts, bundle, config: explain(facts, bundle, config, transport))
    output = tmp_path / "endpoint-failure"
    assert cli.main(["--artifacts", str(run_dir), "--output", str(output)]) == 1
    assert (output / "facts.json").is_file()
    error = (output / "analysis_error.json").read_text()
    assert "503" in error
    assert "private-test-key" not in error
    assert not (output / "report.md").exists()
    assert not (output / "report.json").exists()


def test_endpoint_check_needs_no_artifacts_or_output(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda _: object())
    monkeypatch.setattr(cli, "check_endpoint", lambda _: {"status": "chat_endpoint_reachable"})
    assert cli.main(["--check-endpoint"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "chat_endpoint_reachable"


def test_endpoint_check_ignores_env_artifact_default(tmp_path, monkeypatch, capsys):
    env_file = tmp_path / "paths.env"
    env_file.write_text("ANALYZER_ARTIFACTS=/does/not/exist\nANALYZER_OUTPUT=/unused\n")
    monkeypatch.setattr(cli, "load_settings", lambda _: object())
    monkeypatch.setattr(cli, "check_endpoint", lambda _: {"probe": "tiny_chat"})
    assert cli.main(["--check-endpoint", "--env-file", str(env_file)]) == 0
    assert json.loads(capsys.readouterr().out)["probe"] == "tiny_chat"


def test_endpoint_check_failure_returns_nonzero(monkeypatch, capsys):
    from auto_analyzer.llm import LLMError

    def fail(_):
        raise LLMError("MaaS request failed (HTTP 502)")

    monkeypatch.setattr(cli, "load_settings", lambda _: object())
    monkeypatch.setattr(cli, "check_endpoint", fail)
    assert cli.main(["--check-endpoint"]) == 1
    assert "HTTP 502" in capsys.readouterr().err


def test_endpoint_check_accepts_artifacts_for_same_input_probe(run_dir, monkeypatch, capsys):
    def check(settings, *, facts):
        assert len(facts.candidates) == 2
        return {"status": "chat_endpoint_reachable", "probe": "analysis_input"}

    monkeypatch.setattr(cli, "load_settings", lambda _: object())
    monkeypatch.setattr(cli, "check_endpoint", check)
    assert cli.main(["--check-endpoint", "--artifacts", str(run_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["probe"] == "analysis_input"
