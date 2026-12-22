"""Optional Ragas diagnostics over selected AutoRAG examples."""

from importlib.metadata import version as package_version
import asyncio
import math
import os
import ssl
import time

from .config import Settings
from .schemas import Fact, RagasEvaluation, RagasMetricResult, RagasMetricSummary, RunFacts


class RagasError(ValueError):
    pass


def _selected_samples(facts: RunFacts, limit: int) -> list[dict]:
    samples = []
    for example in facts.examples:
        reference = " / ".join(example.row.correct_answers).strip()
        contexts = [context.text for context in example.row.answer_contexts]
        if not reference or not contexts:
            continue
        refs = [example.evidence_ref]
        if example.benchmark_ref is not None:
            refs.append(example.benchmark_ref)
        samples.append({
            "example_id": example.id,
            "candidate": example.candidate,
            "user_input": example.row.question,
            "response": example.row.answer,
            "retrieved_contexts": contexts,
            "reference": reference,
            "evidence_refs": refs,
        })
    return samples[:limit]


def _metric_inputs(metric_name: str, sample: dict) -> dict:
    keys = {
        "faithfulness": ("user_input", "response", "retrieved_contexts"),
        "context_recall": ("user_input", "retrieved_contexts", "reference"),
    }.get(metric_name, ("user_input", "response", "retrieved_contexts", "reference"))
    return {key: sample[key] for key in keys}


def _build_components(settings: Settings):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    try:
        import instructor
        import httpx2
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextRecall, Faithfulness
    except ImportError as exc:
        raise RagasError(
            "Ragas dependencies are not installed; run: uv sync --locked --group ragas"
        ) from exc

    verify = ssl.create_default_context(cafile=settings.ca_file) if settings.ca_file else True
    http_client = httpx2.AsyncClient(timeout=settings.timeout, verify=verify)
    client = AsyncOpenAI(
        base_url=settings.url.removesuffix("/chat/completions"),
        api_key=settings.api_key.get_secret_value() or "anonymous",
        max_retries=settings.ragas_retries,
        http_client=http_client,
    )
    model_args = {"temperature": 0, "max_tokens": settings.ragas_max_tokens}
    if settings.enable_thinking is not None:
        model_args["extra_body"] = {"chat_template_kwargs": {"enable_thinking": settings.enable_thinking}}
    llm = llm_factory(
        settings.model, client=client, mode=instructor.Mode.MD_JSON, **model_args
    )
    metrics = [Faithfulness(llm=llm), ContextRecall(llm=llm)]
    return llm, metrics, package_version("ragas")


def evaluate_ragas(
    facts: RunFacts,
    settings: Settings,
    *,
    limit: int = 2,
    llm=None,
    metrics=None,
    ragas_version: str | None = None,
) -> RagasEvaluation:
    """Evaluate a bounded sample; results are diagnostics, not ranking inputs."""
    if limit < 1:
        raise RagasError("--ragas-limit must be at least 1")
    samples = _selected_samples(facts, limit)
    if not samples:
        raise RagasError("No selected example has both a reference answer and retrieved passages")
    if llm is None or metrics is None:
        llm, metrics, ragas_version = _build_components(settings)

    started = time.monotonic()
    async def score_all():
        scored = []
        for metric in metrics:
            for sample in samples:
                try:
                    result = await metric.ascore(**_metric_inputs(metric.name, sample))
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    status_text = f" (HTTP {status})" if isinstance(status, int) else ""
                    raise RagasError(
                        f"Ragas {metric.name} failed for {sample['example_id']}{status_text}"
                    ) from exc
                value = result.value
                score = float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None
                reason = (result.reason[:300] if isinstance(result.reason, str)
                          and result.reason.strip() else None)
                scored.append(RagasMetricResult(
                    metric=metric.name,
                    example_id=sample["example_id"],
                    candidate=sample["candidate"],
                    score=score,
                    reason=reason,
                ))
        return scored

    results = asyncio.run(score_all())

    summaries = []
    for candidate in dict.fromkeys(result.candidate for result in results):
        for metric_name in dict.fromkeys(result.metric for result in results):
            matching = [result for result in results
                        if result.candidate == candidate and result.metric == metric_name]
            valid = [result.score for result in matching if result.score is not None]
            exported = next((metric.mean for summary in facts.candidates
                             if summary.name == candidate for metric in summary.metrics
                             if metric.evaluator == "unitxt" and metric.name == metric_name), None)
            mean = sum(valid) / len(valid) if valid else None
            difference = mean - exported if mean is not None and exported is not None else None
            summaries.append(RagasMetricSummary(
                metric=metric_name, candidate=candidate, mean=mean,
                valid_count=len(valid), total_count=len(matching),
                exported_mean=exported, difference_from_exported=difference,
            ))

    diagnostics = []
    by_candidate_metric = {(summary.candidate, summary.metric): summary for summary in summaries}
    for candidate in dict.fromkeys(result.candidate for result in results):
        recall = by_candidate_metric.get((candidate, "context_recall"))
        faithfulness = by_candidate_metric.get((candidate, "faithfulness"))
        if (recall and recall.mean is not None and recall.mean >= 0.8
                and faithfulness and faithfulness.mean is not None and faithfulness.mean <= 0.5):
            diagnostics.append(
                f"{candidate}: sampled passages cover expected information but the sampled answers are weakly supported; investigate generation or evaluation before chunking."
            )
        faithfulness_summary = faithfulness
        if (faithfulness_summary and faithfulness_summary.difference_from_exported is not None
                and round(faithfulness_summary.difference_from_exported, 4) != 0):
            diagnostics.append(
                f"{candidate}: sampled Ragas faithfulness differs from full-run Unitxt faithfulness by {faithfulness_summary.difference_from_exported:.3f}; sample coverage and evaluator differences can both affect this gap."
            )

    limitations = [
        "Ragas scores are independent diagnostics and do not replace exported Unitxt measurements.",
        "Ragas results cover selected development examples, not the full evaluation set.",
    ]
    if any(result.score is None for result in results):
        limitations.append("At least one Ragas result was missing or non-finite.")
    return RagasEvaluation(
        source="opendatahub-io/ragas",
        version=ragas_version or "unknown",
        model=settings.model,
        metrics=[metric.name for metric in metrics],
        sample_limit=limit,
        elapsed_seconds=round(time.monotonic() - started, 3),
        results=results,
        summaries=summaries,
        diagnostics=diagnostics,
        limitations=limitations,
    )


def append_ragas_facts(facts: RunFacts, evaluation: RagasEvaluation) -> None:
    examples = {example.id: example for example in facts.examples}
    for result in evaluation.results:
        example = examples[result.example_id]
        evidence_refs = [example.evidence_ref]
        if example.benchmark_ref is not None:
            evidence_refs.append(example.benchmark_ref)
        facts.facts.append(Fact(
            id=f"fact:{len(facts.facts) + 1}",
            category="ragas_evaluation",
            observation=f"Independent Ragas {result.metric} check for {result.candidate}.",
            values={
                "metric": result.metric,
                "evaluator": "ragas",
                "example_id": result.example_id,
                "score": result.score,
                "reason": result.reason,
            },
            evidence_refs=evidence_refs,
        ))
    facts.ragas = evaluation
    for summary in evaluation.summaries:
        refs = [example.evidence_ref for result in evaluation.results
                if result.candidate == summary.candidate and result.metric == summary.metric
                for example in [examples[result.example_id]]]
        facts.facts.append(Fact(
            id=f"fact:{len(facts.facts) + 1}",
            category="ragas_evaluation",
            observation=f"Independent Ragas {summary.metric} summary for {summary.candidate}.",
            values=summary.model_dump(mode="json"),
            evidence_refs=refs,
        ))
    for diagnostic in evaluation.diagnostics:
        facts.limitations.append(diagnostic)
    facts.limitations.extend(evaluation.limitations)
