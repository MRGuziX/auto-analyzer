import json
import shutil

import pytest

import auto_analyzer.__main__ as cli
from auto_analyzer.artifacts import load_bundle
from auto_analyzer.compare import compare_runs
from auto_analyzer.diagnostics import compute_facts
from auto_analyzer.report import render_comparison_markdown


def _write_json(path, value):
    path.write_text(json.dumps(value))


def _changed_run(run_dir, tmp_path):
    changed = tmp_path / "changed-run"
    shutil.copytree(run_dir, changed)
    pattern_path = changed / "rag-templates-optimization" / "arbitrary-id" / "rag_patterns" / "alpha" / "pattern.json"
    pattern = json.loads(pattern_path.read_text())
    pattern["settings"]["chunking"]["chunk_size"] = 256
    pattern["evaluation"]["metrics"][0]["scores"]["mean"] = 0.95
    _write_json(pattern_path, pattern)

    results_path = changed / "rag-templates-optimization" / "arbitrary-id" / "rag_patterns" / "alpha" / "evaluation_results.json"
    rows = json.loads(results_path.read_text())
    for row in rows:
        row["metrics"][0]["score"] = 0.95
    _write_json(results_path, rows)
    return changed


def test_compare_runs_reports_scores_settings_and_recommendations(run_dir, tmp_path):
    baseline_bundle = load_bundle(run_dir)
    changed_dir = _changed_run(run_dir, tmp_path)
    comparison_bundle = load_bundle(changed_dir)
    comparison = compare_runs(
        baseline_bundle, compute_facts(baseline_bundle),
        comparison_bundle, compute_facts(comparison_bundle),
    )
    alpha = next(candidate for candidate in comparison.candidates if candidate.name == "alpha")
    assert alpha.objective_delta == pytest.approx(0.15)
    assert next(metric for metric in alpha.metrics if metric.metric == "answer_correctness").delta == pytest.approx(0.15)
    assert [(difference.setting_path, difference.baseline_value, difference.comparison_value)
            for difference in alpha.setting_differences] == [("chunking.chunk_size", 128, 256)]
    assert any(recommendation.area == "experiment_setting" for recommendation in comparison.recommendations)
    assert comparison.benchmark.common_pair_count == 2


def test_comparison_markdown_explains_actions(run_dir, tmp_path):
    baseline_bundle = load_bundle(run_dir)
    changed_dir = _changed_run(run_dir, tmp_path)
    comparison_bundle = load_bundle(changed_dir)
    comparison = compare_runs(
        baseline_bundle, compute_facts(baseline_bundle),
        comparison_bundle, compute_facts(comparison_bundle),
    )
    markdown = render_comparison_markdown(
        comparison,
        baseline_facts=compute_facts(baseline_bundle),
        comparison_facts=compute_facts(comparison_bundle),
    )
    assert "AutoRAG run comparison" in markdown
    assert "Candidate objective changes" in markdown
    assert "Changed experiment settings" in markdown
    assert "For your consideration" in markdown
    assert "Try changing `chunking.chunk_size`" in markdown
    assert "Expand and diversify the benchmark" in markdown
    assert "Dataset and benchmark action plan" in markdown
    assert "Pattern verdicts" in markdown


def test_comparison_detects_changed_benchmark(run_dir, tmp_path):
    changed_dir = _changed_run(run_dir, tmp_path)
    benchmark_path = changed_dir / "documents-discovery" / "id" / "test_data"
    benchmark = json.loads(benchmark_path.read_text())
    benchmark[0]["correct_answers"] = ["Discover, extract, optimize, and evaluate"]
    _write_json(benchmark_path, benchmark)
    baseline_bundle = load_bundle(run_dir)
    comparison_bundle = load_bundle(changed_dir)
    comparison = compare_runs(
        baseline_bundle, compute_facts(baseline_bundle),
        comparison_bundle, compute_facts(comparison_bundle),
    )
    assert comparison.benchmark.changed
    assert comparison.benchmark.common_pair_count == 1
    assert any(recommendation.title == "Use one fixed benchmark"
               for recommendation in comparison.recommendations)


def test_comparison_with_no_shared_pairs_is_explicitly_invalid(run_dir, tmp_path):
    changed_dir = _changed_run(run_dir, tmp_path)
    benchmark_path = changed_dir / "documents-discovery" / "id" / "test_data"
    benchmark = json.loads(benchmark_path.read_text())
    for row in benchmark:
        row["correct_answers"] = [f"Changed reference for {row['question']}"]
    _write_json(benchmark_path, benchmark)
    baseline_bundle = load_bundle(run_dir)
    comparison_bundle = load_bundle(changed_dir)
    comparison = compare_runs(
        baseline_bundle, compute_facts(baseline_bundle),
        comparison_bundle, compute_facts(comparison_bundle),
    )
    markdown = render_comparison_markdown(comparison)
    assert comparison.benchmark.common_pair_count == 0
    assert "Not a valid experiment comparison" in markdown
    assert "Changed, but benchmark differs" in markdown
    assert any(recommendation.title == "Rerun the baseline on the new benchmark"
               for recommendation in comparison.recommendations)


def test_cli_comparison_is_deterministic_and_overwrites(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_settings", lambda *args: (_ for _ in ()).throw(AssertionError("Unexpected settings load")))
    monkeypatch.setattr(cli, "explain", lambda *args: (_ for _ in ()).throw(AssertionError("Unexpected model call")))
    monkeypatch.delenv("ANALYZER_COMPARE_RUNS", raising=False)
    changed_dir = _changed_run(run_dir, tmp_path)
    output = tmp_path / "comparison"
    env_file = tmp_path / "comparison.env"
    env_file.write_text(
        f"ANALYZER_COMPARE_RUNS=true\nANALYZER_BASELINE_ARTIFACTS={run_dir}\n"
        f"ANALYZER_COMPARISON_ARTIFACTS={changed_dir}\nANALYZER_COMPARISON_OUTPUT={output}\n"
    )
    assert cli.main(["--env-file", str(env_file)]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["mode"] == "run_comparison"
    assert report["provenance"] == {"request_count": 0}
    assert (output / "baseline-facts.json").is_file()
    assert (output / "comparison-facts.json").is_file()
    assert (output / "comparison.json").is_file()
    assert (output / "report.md").is_file()
    (output / "report.json").write_text('{"stale": true}')
    assert cli.main(["--env-file", str(env_file), "--compare-runs"]) == 0
    assert json.loads((output / "report.json").read_text())["mode"] == "run_comparison"
    assert not (output / "analysis_error.json").exists()


def test_cli_rejects_mismatched_objectives(run_dir, tmp_path):
    changed_dir = _changed_run(run_dir, tmp_path)
    pattern_path = changed_dir / "rag-templates-optimization" / "arbitrary-id" / "rag_patterns" / "alpha" / "pattern.json"
    pattern = json.loads(pattern_path.read_text())
    pattern["evaluation"]["metrics"][0]["name"] = "context_correctness"
    _write_json(pattern_path, pattern)
    output = tmp_path / "failed-comparison"
    assert cli.main([
        "--compare-runs", "--baseline-artifacts", str(run_dir),
        "--comparison-artifacts", str(changed_dir), "--comparison-output", str(output),
    ]) == 1
    assert json.loads((output / "analysis_error.json").read_text())["error_type"] == "ArtifactError"
