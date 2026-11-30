"""Deterministic comparison of two exported AutoRAG runs."""

from copy import deepcopy
from typing import Any

from .artifacts import Bundle, example_key
from .schemas import (
    BenchmarkComparison, CandidateComparison, ComparisonRecommendation, MetricComparison,
    RunComparison, RunFacts, SettingDifference,
)


def _flatten_settings(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: deepcopy(value)}
    flattened = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        flattened.update(_flatten_settings(item, path))
    return flattened


def _benchmark_artifact(facts: RunFacts):
    return next((artifact for artifact in facts.artifacts
                 if artifact.path.endswith("/test_data")), None)


def _candidate_metrics(facts: RunFacts) -> dict[tuple[str, str, str], float | None]:
    return {
        (candidate.name, metric.evaluator, metric.name): metric.mean
        for candidate in facts.candidates for metric in candidate.metrics
    }


def _benchmark_comparison(
    baseline_bundle: Bundle, baseline: RunFacts,
    comparison_bundle: Bundle, comparison: RunFacts,
) -> BenchmarkComparison:
    baseline_artifact = _benchmark_artifact(baseline)
    comparison_artifact = _benchmark_artifact(comparison)
    baseline_pairs = {example_key(row) for row in baseline_bundle.benchmark}
    comparison_pairs = {example_key(row) for row in comparison_bundle.benchmark}
    return BenchmarkComparison(
        baseline_path=baseline_artifact.path if baseline_artifact else None,
        comparison_path=comparison_artifact.path if comparison_artifact else None,
        baseline_available=baseline_artifact is not None,
        comparison_available=comparison_artifact is not None,
        baseline_sha256=baseline_artifact.sha256 if baseline_artifact else None,
        comparison_sha256=comparison_artifact.sha256 if comparison_artifact else None,
        changed=(baseline_artifact.sha256 != comparison_artifact.sha256
                 if baseline_artifact and comparison_artifact else False),
        baseline_question_count=len(baseline_bundle.benchmark),
        comparison_question_count=len(comparison_bundle.benchmark),
        common_pair_count=len(baseline_pairs & comparison_pairs),
        baseline_only_pair_count=len(baseline_pairs - comparison_pairs),
        comparison_only_pair_count=len(comparison_pairs - baseline_pairs),
        baseline_quality_flags=baseline.benchmark.quality_flags if baseline.benchmark else [],
        comparison_quality_flags=comparison.benchmark.quality_flags if comparison.benchmark else [],
    )


def _recommendations(
    comparison: RunComparison, baseline: RunFacts, comparison_facts: RunFacts,
) -> list[ComparisonRecommendation]:
    recommendations = []
    benchmark = comparison.benchmark

    if benchmark and (not benchmark.baseline_available or not benchmark.comparison_available):
        recommendations.append(ComparisonRecommendation(
            area="benchmark", title="Restore benchmark evidence",
            rationale="At least one run does not export benchmark data, so dataset changes cannot be audited.",
            validation_plan="Export test_data with both runs and compare question/reference pairs and artifact hashes.",
            success_measure="Both runs use an identifiable benchmark artifact with stable question/reference identities.",
        ))
    elif benchmark and benchmark.changed:
        if benchmark.common_pair_count == 0:
            recommendations.append(ComparisonRecommendation(
                area="benchmark", title="Rerun the baseline on the new benchmark",
                rationale=(
                    f"The runs share no question/reference pairs, and the benchmark changed from "
                    f"{benchmark.baseline_question_count} to {benchmark.comparison_question_count} questions. "
                    "Lower run-4 scores can therefore mean the new benchmark is harder, not that the fixes failed."
                ),
                validation_plan=(
                    "Keep the run-4 benchmark fixed, rerun the unchanged run-3 configurations on it, "
                    "then compare the same 25 question/reference pairs."
                ),
                success_measure=(
                    "Both runs use the same benchmark SHA-256 and every compared question/reference pair is shared."
                ),
            ))
        else:
            recommendations.append(ComparisonRecommendation(
                area="benchmark", title="Use one fixed benchmark",
                rationale="The benchmark artifact changed between runs, so score deltas mix dataset and experiment effects.",
                validation_plan="Rerun both configurations on the same benchmark JSON before interpreting metric changes.",
                success_measure="Both runs report the same benchmark SHA-256 and identical question/reference pairs.",
            ))

    small_benchmark = any(
        benchmark and flag in getattr(benchmark, f"{side}_quality_flags")
        for side in ("baseline", "comparison")
        for flag in ("small_question_set", "uncovered_source_documents")
    )
    if small_benchmark:
        recommendations.append(ComparisonRecommendation(
            area="benchmark", title="Expand and diversify the benchmark",
            rationale="A small benchmark or uncovered source documents make candidate differences hard to interpret.",
            validation_plan="Add independent questions with multiple reference answers and gold document keys; cover every important source document.",
            success_measure="At least 30 unique question/reference pairs cover all important source documents and expected answer formulations.",
        ))

    scored_with_changes = [
        candidate for candidate in comparison.candidates
        if candidate.objective_delta not in (None, 0) and candidate.setting_differences
    ]
    if scored_with_changes:
        candidate = scored_with_changes[0]
        changed_paths = ", ".join(diff.setting_path for diff in candidate.setting_differences[:5])
        recommendations.append(ComparisonRecommendation(
            area="experiment_setting", title="Isolate setting changes",
            rationale=f"{candidate.name}'s score changed while these settings changed: {changed_paths}.",
            validation_plan="Change one setting at a time from a fixed baseline, keep the benchmark fixed, and repeat each configuration.",
            success_measure="A single controlled setting change reproduces the score change on an untouched evaluation set.",
        ))

    common_setting_paths = set.intersection(*[
        {difference.setting_path for difference in candidate.setting_differences}
        for candidate in comparison.candidates
    ]) if comparison.candidates else set()
    objective_regressed = comparison.candidates and all(
        candidate.objective_delta is not None and candidate.objective_delta < 0
        for candidate in comparison.candidates
    )
    language_changed = "generation.language.code" in common_setting_paths
    faithfulness_regressed = comparison.candidates and all(
        any(metric.metric == "faithfulness" and metric.delta is not None and metric.delta < 0
            for metric in candidate.metrics)
        for candidate in comparison.candidates
    )
    context_stable_or_improved = comparison.candidates and all(
        any(metric.metric == "context_correctness" and metric.delta is not None and metric.delta >= 0
            for metric in candidate.metrics)
        for candidate in comparison.candidates
    )
    if objective_regressed and language_changed and faithfulness_regressed and context_stable_or_improved:
        recommendations.append(ComparisonRecommendation(
            area="experiment_setting", title="Test generation language separately",
            rationale="Every candidate regressed after the generation language changed, while context correctness stayed stable or improved. This points to generation/evaluation language compatibility rather than retrieval coverage.",
            validation_plan="On one fixed benchmark, rerun the best baseline candidate with the original and changed generation language while holding chunking and retrieval fixed.",
            success_measure="Answer correctness and faithfulness recover with the original language, or the Polish benchmark references/evaluator are corrected for the changed language.",
        ))

    changed_scores_same_settings = [
        candidate for candidate in comparison.candidates
        if candidate.objective_delta not in (None, 0) and not candidate.setting_differences
    ]
    if changed_scores_same_settings:
        recommendations.append(ComparisonRecommendation(
            area="evaluation", title="Check repeatability before tuning",
            rationale="A candidate score changed without an exported setting difference, so run variability or evaluation behavior may explain the delta.",
            validation_plan="Repeat the same configuration and benchmark, then inspect score variance and any changed evaluator settings.",
            success_measure="Repeated runs show a stable score or an explainable variance range.",
        ))

    if comparison.baseline_only_candidates or comparison.comparison_only_candidates:
        recommendations.append(ComparisonRecommendation(
            area="evidence", title="Align candidate exports",
            rationale="The runs do not contain the same candidate names, so candidate-to-candidate comparison is incomplete.",
            validation_plan="Export the same candidate configurations in both runs or record a explicit candidate mapping.",
            success_measure="Every compared candidate is present in both runs with stable identities.",
        ))

    return recommendations[:4]


def compare_runs(
    baseline_bundle: Bundle, baseline: RunFacts,
    comparison_bundle: Bundle, comparison: RunFacts,
) -> RunComparison:
    if baseline.objective != comparison.objective or baseline.objective_evaluator != comparison.objective_evaluator:
        raise ValueError("Runs must use the same optimization objective and evaluator")

    baseline_candidates = {candidate.name: candidate for candidate in baseline.candidates}
    comparison_candidates = {candidate.name: candidate for candidate in comparison.candidates}
    baseline_metrics = _candidate_metrics(baseline)
    comparison_metrics = _candidate_metrics(comparison)
    candidates = []

    for name in sorted(baseline_candidates.keys() & comparison_candidates.keys()):
        left = baseline_candidates[name]
        right = comparison_candidates[name]
        objective_delta = (right.objective_score - left.objective_score
                           if left.objective_score is not None and right.objective_score is not None else None)
        metrics = []
        for key in sorted(set(baseline_metrics) & set(comparison_metrics)):
            candidate_name, evaluator, metric_name = key
            if candidate_name != name:
                continue
            baseline_score = baseline_metrics[key]
            comparison_score = comparison_metrics[key]
            metrics.append(MetricComparison(
                candidate=name, metric=metric_name, evaluator=evaluator,
                baseline_score=baseline_score, comparison_score=comparison_score,
                delta=(comparison_score - baseline_score
                       if baseline_score is not None and comparison_score is not None else None),
            ))

        baseline_settings = _flatten_settings(left.settings)
        comparison_settings = _flatten_settings(right.settings)
        differences = [SettingDifference(
            candidate=name, setting_path=path,
            baseline_value=baseline_settings.get(path), comparison_value=comparison_settings.get(path),
        ) for path in sorted(set(baseline_settings) | set(comparison_settings))
            if baseline_settings.get(path) != comparison_settings.get(path)]
        candidates.append(CandidateComparison(
            name=name, baseline_objective_score=left.objective_score,
            comparison_objective_score=right.objective_score, objective_delta=objective_delta,
            metrics=metrics, setting_differences=differences,
        ))
    candidates.sort(key=lambda candidate: (candidate.objective_delta is None,
                                           -(candidate.objective_delta or 0), candidate.name))

    result = RunComparison(
        baseline_root=baseline.artifact_root, comparison_root=comparison.artifact_root,
        baseline_run_id=baseline.run_id, comparison_run_id=comparison.run_id,
        objective=baseline.objective, objective_evaluator=baseline.objective_evaluator,
        candidates=candidates,
        baseline_only_candidates=sorted(baseline_candidates.keys() - comparison_candidates.keys()),
        comparison_only_candidates=sorted(comparison_candidates.keys() - baseline_candidates.keys()),
        benchmark=_benchmark_comparison(baseline_bundle, baseline, comparison_bundle, comparison),
    )
    result.recommendations = _recommendations(result, baseline, comparison)
    result.limitations = [
        "Run comparison is observational; setting changes and score changes do not prove causation.",
        "Candidate names must represent the same configuration across runs before treating deltas as controlled comparisons.",
        "Metric deltas are not reliable evidence when benchmarks, examples, or evaluator implementations differ.",
        "A better score does not establish a better pattern without an untouched evaluation set.",
    ]
    return result
