import json
import shutil

import pytest

from auto_analyzer.artifacts import ArtifactError, load_bundle
from auto_analyzer.diagnostics import compute_facts


def test_benchmark_joins_follow_content_not_record_order(run_dir):
    path = next(run_dir.glob("**/beta/evaluation_results.json"))
    rows = json.loads(path.read_text())
    path.write_text(json.dumps(rows[::-1]))
    bundle = load_bundle(run_dir)
    beta = next(c for c in bundle.candidates if c.pattern.name == "beta")
    assert beta.examples[0].gold_document_keys == ["optimization.md"]
    assert bundle.resolve(beta.examples[0].benchmark_ref)["question"] == "Name the optimizer"


def test_duplicate_questions_and_references_do_not_join(run_dir):
    path = next(run_dir.glob("**/alpha/evaluation_results.json"))
    rows = json.loads(path.read_text())
    path.write_text(json.dumps([rows[0], rows[0]]))
    bundle = load_bundle(run_dir)
    alpha = next(c for c in bundle.candidates if c.pattern.name == "alpha")
    assert all(e.gold_document_keys is None for e in alpha.examples)
    assert any("ambiguous benchmark" in note for note in bundle.limitations)


def test_different_references_do_not_join_on_question_alone(run_dir):
    path = next(run_dir.glob("**/alpha/evaluation_results.json"))
    rows = json.loads(path.read_text())
    rows[0]["correct_answers"] = ["Different reference"]
    path.write_text(json.dumps(rows))
    bundle = load_bundle(run_dir)
    assert next(c for c in bundle.candidates if c.pattern.name == "alpha").examples[0].gold_document_keys is None


def test_rejects_ambiguous_optimization_roots(run_dir):
    source = run_dir / "rag-templates-optimization/arbitrary-id"
    shutil.copytree(source, source.with_name("another-id"))
    with pytest.raises(ArtifactError, match="Multiple optimization"):
        load_bundle(run_dir)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_json_is_not_a_valid_measurement(run_dir, value):
    path = next(run_dir.glob("**/alpha/pattern.json"))
    path.write_text(path.read_text().replace('"mean": 0.8', '"mean": ' + value))
    with pytest.raises(ArtifactError, match="valid JSON"):
        load_bundle(run_dir)


def test_status_only_run_preserves_failure_evidence(run_dir):
    shutil.rmtree(run_dir / "rag-templates-optimization")
    status = next(run_dir.glob("**/component_status.json"))
    data = json.loads(status.read_text())
    data["stages"][0]["status"] = {"state": "failed", "message": "Conversion failed"}
    status.write_text(json.dumps(data))
    facts = compute_facts(load_bundle(run_dir))
    assert facts.candidates == []
    assert facts.objective is None
    assert any(f.values.get("stages", [{}])[0].get("state") == "failed" for f in facts.facts)
    assert any(f.values.get("stages", [{}])[0].get("message") == "Conversion failed" for f in facts.facts)
    assert any("No complete candidates" in note for note in facts.limitations)


def test_partial_candidates_are_explicitly_omitted(run_dir):
    next(run_dir.glob("**/alpha/evaluation_results.json")).unlink()
    bundle = load_bundle(run_dir)
    assert [c.pattern.name for c in bundle.candidates] == ["beta"]
    assert any("Incomplete candidate" in note for note in bundle.limitations)


def test_empty_directory_is_not_a_failed_run(tmp_path):
    with pytest.raises(ArtifactError, match="No complete candidate exports or component statuses"):
        load_bundle(tmp_path)


def test_sources_cannot_escape_the_bundle(run_dir, tmp_path):
    original = next(run_dir.glob("**/alpha/pattern.json"))
    external = tmp_path / "external.json"
    external.write_text(original.read_text())
    original.unlink()
    original.symlink_to(external)
    with pytest.raises(ArtifactError, match="leaves"):
        load_bundle(run_dir)
