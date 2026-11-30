from types import SimpleNamespace

import pytest

from auto_analyzer.config import Settings
from auto_analyzer.ragas import RagasError, append_ragas_facts, evaluate_ragas


def settings():
    return Settings(
        url="https://maas.example/v1/chat/completions",
        model="test-model",
        api_key="private-test-key",
    )


class FakeMetric:
    def __init__(self, name, score=0.75):
        self.name = name
        self.score_value = score
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(value=self.score_value, reason="synthetic result")


def test_ragas_uses_only_metric_specific_inputs(bundle_facts):
    _, facts = bundle_facts
    faithfulness = FakeMetric("faithfulness")
    context_recall = FakeMetric("context_recall")
    evaluation = evaluate_ragas(
        facts, settings(), limit=1, llm=object(),
        metrics=[faithfulness, context_recall], ragas_version="test",
    )
    assert len(evaluation.results) == 2
    assert len(evaluation.summaries) == 2
    assert all(summary.mean == 0.75 and summary.valid_count == 1 for summary in evaluation.summaries)
    assert set(faithfulness.calls[0]) == {"user_input", "response", "retrieved_contexts"}
    assert set(context_recall.calls[0]) == {"user_input", "retrieved_contexts", "reference"}
    append_ragas_facts(facts, evaluation)
    assert facts.ragas is evaluation
    assert [fact.category for fact in facts.facts[-2:]] == ["ragas_evaluation", "ragas_evaluation"]
    assert all(fact.evidence_refs for fact in facts.facts[-2:])


def test_ragas_separates_retrieval_and_generation_problems(bundle_facts):
    _, facts = bundle_facts
    metrics = [FakeMetric("faithfulness", score=0.0), FakeMetric("context_recall", score=1.0)]
    evaluation = evaluate_ragas(
        facts, settings(), limit=1, llm=object(), metrics=metrics, ragas_version="test",
    )
    assert any("investigate generation or evaluation before chunking" in diagnostic
               for diagnostic in evaluation.diagnostics)


def test_ragas_rejects_non_finite_result_without_losing_safe_error(bundle_facts):
    _, facts = bundle_facts
    metric = FakeMetric("faithfulness", score=float("nan"))
    evaluation = evaluate_ragas(
        facts, settings(), limit=1, llm=object(), metrics=[metric], ragas_version="test",
    )
    assert evaluation.results[0].score is None
    assert any("non-finite" in limitation for limitation in evaluation.limitations)


def test_ragas_failure_does_not_echo_exception_details(bundle_facts):
    _, facts = bundle_facts

    class FailingMetric:
        name = "faithfulness"

        async def ascore(self, **kwargs):
            raise RuntimeError("private-test-key")

    with pytest.raises(RagasError, match="failed for example:"):
        evaluate_ragas(
            facts, settings(), limit=1, llm=object(),
            metrics=[FailingMetric()], ragas_version="test",
        )
