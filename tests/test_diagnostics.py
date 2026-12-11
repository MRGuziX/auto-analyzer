import json

import pytest

from auto_analyzer.artifacts import ArtifactError, load_bundle
from auto_analyzer.diagnostics import compute_facts


def test_ranking_uses_the_objective_and_checks_all_means(bundle_facts):
    bundle, facts = bundle_facts
    selection = next(f for f in facts.facts if f.category == "selection")
    assert selection.values["leading_candidate"] == "alpha"
    assert selection.values["gap"] == 0.2
    assert facts.candidates[1].metrics[1].mean > facts.candidates[0].metrics[1].mean
    checks = [f for f in facts.facts if f.category == "evaluation"]
    assert len(checks) == 4
    assert all(f.values["consistent_with_rounding"] for f in checks)
    assert facts.total_examples == 4
    for fact in facts.facts:
        for ref in fact.evidence_refs:
            bundle.resolve(ref)
    assert facts.benchmark.question_count == 2
    assert facts.benchmark.unique_question_reference_count == 2
    assert "small_question_set" in facts.benchmark.quality_flags
    assert "uncovered_source_documents" in facts.benchmark.quality_flags
    assert facts.benchmark.uncovered_document_keys == ["uncovered.md"]
    assert any(f.category == "benchmark" for f in facts.facts)
    assert facts.benchmark_audit is not None
    assert facts.benchmark_audit.low_complexity_question_count == 2
    assert facts.benchmark_audit.weak_reference_question_count == 2
    assert facts.benchmark_audit.non_discriminating_question_count == 1
    assert {recommendation.area for recommendation in facts.benchmark_audit.recommendations} >= {
        "dataset_size", "question_complexity", "references", "coverage"
    }
    assert all(item.candidate_scores.keys() == {"alpha", "beta"}
               for item in facts.benchmark_audit.question_audits)


def test_benchmark_quality_flags_missing_gold_documents(run_dir):
    path = next(run_dir.glob("documents-discovery/*/test_data"))
    rows = json.loads(path.read_text())
    rows[0]["correct_answer_document_keys"] = []
    path.write_text(json.dumps(rows))
    facts = compute_facts(load_bundle(run_dir))
    assert facts.benchmark.missing_gold_document_key_count == 1
    assert "missing_gold_document_keys" in facts.benchmark.quality_flags
    assert any("questions without gold document keys" in note for note in facts.limitations)


def test_missing_objective_score_is_not_zero_and_prevents_ranking(run_dir):
    path = next(run_dir.glob("**/alpha/evaluation_results.json"))
    rows = json.loads(path.read_text())
    rows[0]["metrics"][0]["score"] = None
    path.write_text(json.dumps(rows))
    facts = compute_facts(load_bundle(run_dir))
    alpha = next(c for c in facts.candidates if c.name == "alpha")
    assert alpha.objective_score is None
    assert alpha.metrics[0].valid_count == 1
    assert alpha.metrics[0].recomputed_mean == 0.7
    assert next(f for f in facts.facts if f.category == "selection").values["leading_candidate"] == "beta"


def test_inconsistent_objective_mean_does_not_select_winner(run_dir):
    path = next(run_dir.glob("**/alpha/pattern.json"))
    data = json.loads(path.read_text())
    data["evaluation"]["metrics"][0]["scores"]["mean"] = 0.99
    path.write_text(json.dumps(data))
    facts = compute_facts(load_bundle(run_dir))
    assert next(c for c in facts.candidates if c.name == "alpha").objective_score is None
    assert any("objective mean is inconsistent" in note for note in facts.limitations)


def test_independently_rounded_unitxt_scores_still_rank(run_dir):
    directory = next(run_dir.glob("**/alpha/pattern.json")).parent
    pattern = json.loads((directory / "pattern.json").read_text())
    pattern["evaluation"]["metrics"][0]["scores"]["mean"] = 0.6001
    (directory / "pattern.json").write_text(json.dumps(pattern))
    rows = json.loads((directory / "evaluation_results.json").read_text())
    rows.append(dict(rows[0], question="Third case", metrics=[dict(m) for m in rows[0]["metrics"]]))
    for row, score in zip(rows, (0.6, 0.6, 0.6001), strict=True):
        row["metrics"][0]["score"] = score
    (directory / "evaluation_results.json").write_text(json.dumps(rows))
    facts = compute_facts(load_bundle(run_dir))
    assert next(c for c in facts.candidates if c.name == "alpha").objective_score == 0.6001
    assert not any("alpha excluded" in note for note in facts.limitations)


@pytest.mark.parametrize("change", ["missing", "different", "unknown_direction"])
def test_ambiguous_or_unsupported_objectives_fail_explicitly(run_dir, change):
    path = next(run_dir.glob("**/alpha/pattern.json"))
    data = json.loads(path.read_text())
    objective = data["evaluation"]["metrics"][0]
    if change == "missing":
        objective["optimization_metric"] = False
    elif change == "different":
        objective["evaluator"] = "another-evaluator"
    else:
        objective["name"] = "error_to_minimize"
    path.write_text(json.dumps(data))
    with pytest.raises(ArtifactError):
        compute_facts(load_bundle(run_dir))
