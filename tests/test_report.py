import pytest
from pydantic import ValidationError

from auto_analyzer.report import ReportError, render_markdown, validate_analysis
from auto_analyzer.schemas import Analysis, RagasEvaluation, RagasMetricResult


def test_valid_report_resolves_all_evidence(bundle_facts, analysis_data, tmp_path):
    bundle, facts = bundle_facts
    analysis = Analysis.model_validate(analysis_data)
    validate_analysis(analysis, facts, bundle)
    markdown = render_markdown(facts, tmp_path, analysis)
    assert "What worked" in markdown
    assert "0.8000" in markdown
    assert "128, 512" in markdown


def test_analysis_schema_requires_one_finding_per_section(analysis_data):
    analysis = Analysis.model_validate(analysis_data)
    assert len(analysis.what_worked) == 1
    assert len(analysis.needs_attention) == 1
    assert len(analysis.next_experiments) == 1

    analysis_data["what_worked"].append(analysis_data["what_worked"][0])
    analysis_data["needs_attention"].append(analysis_data["needs_attention"][0])
    analysis_data["next_experiments"].append(analysis_data["next_experiments"][0])
    with pytest.raises(ValidationError):
        Analysis.model_validate(analysis_data)


def test_unknown_reference_is_rejected(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    analysis_data["needs_attention"][0]["refs"] = ["invented-id"]
    with pytest.raises(ReportError, match="reference") as exc:
        validate_analysis(Analysis.model_validate(analysis_data), facts, bundle)
    assert "invented-id" in str(exc.value)


def test_ragas_example_ids_are_valid_prompt_references(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    example_id = facts.examples[0].id
    facts.ragas = RagasEvaluation(
        source="opendatahub-io/ragas", version="test", model="test-model",
        metrics=["faithfulness"], sample_limit=1, elapsed_seconds=0,
        results=[RagasMetricResult(metric="faithfulness", example_id=example_id,
                                   candidate="alpha", score=1.0)],
    )
    analysis_data["what_worked"][0]["refs"] = [example_id]
    validate_analysis(Analysis.model_validate(analysis_data), facts, bundle, set())


@pytest.mark.parametrize("candidate,values", [("invented", [128, 512]), ("alpha", [128, 9999])])
def test_unsupported_experiments_are_rejected(bundle_facts, analysis_data, candidate, values):
    bundle, facts = bundle_facts
    analysis_data["next_experiments"][0].update(candidate=candidate, values=values)
    with pytest.raises(ReportError):
        validate_analysis(Analysis.model_validate(analysis_data), facts, bundle)


def test_missing_search_space_allows_review_but_not_parameter_tuning(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    facts.allowed_parameters = {}
    with pytest.raises(ReportError):
        validate_analysis(Analysis.model_validate(analysis_data), facts, bundle)
    analysis_data["next_experiments"][0].update(action="review_evaluation", candidate=None, parameter=None, values=[])
    validate_analysis(Analysis.model_validate(analysis_data), facts, bundle)


def test_benchmark_improvement_recommendation_is_rendered(bundle_facts, analysis_data, tmp_path):
    bundle, facts = bundle_facts
    ref = next(fact.id for fact in facts.facts if fact.category == "benchmark")
    analysis_data["next_experiments"][0].update(
        action="improve_benchmark", candidate=None, parameter=None, values=[],
        rationale="The benchmark has only two unique question/reference pairs.",
        refs=[ref],
    )
    analysis = Analysis.model_validate(analysis_data)
    validate_analysis(analysis, facts, bundle)
    markdown = render_markdown(facts, tmp_path, analysis)
    assert "Benchmark quality" in markdown
    assert "Improve the benchmark JSON" in markdown
    assert "Dataset and benchmark action plan" in markdown
    assert "Add harder, more realistic questions" in markdown
    assert "Pattern verdicts" in markdown
    assert "For your consideration" in markdown
    assert "Add 10–20 more independent question/answer cases" in markdown


def test_invalid_chunk_overlap_is_rejected(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    facts.allowed_parameters["chunk_size"] = [16, 512]
    analysis_data["next_experiments"][0]["values"] = [16, 512]
    with pytest.raises(ReportError, match="overlap"):
        validate_analysis(Analysis.model_validate(analysis_data), facts, bundle)
