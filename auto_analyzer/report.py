"""Validate report references and render human-readable results from measured facts."""

from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

from .artifacts import Bundle
from .schemas import Analysis, RunComparison, RunFacts


class ReportError(ValueError):
    pass


def validate_analysis(analysis: Analysis, facts: RunFacts, bundle: Bundle,
                      example_ids: set[str] | None = None) -> None:
    known = {fact.id for fact in facts.facts} | (
        example_ids if example_ids is not None else {example.id for example in facts.examples}
    )
    if facts.ragas is not None:
        known.update(result.example_id for result in facts.ragas.results)
    invalid_refs = [
        ref
        for item in [*analysis.what_worked, *analysis.needs_attention, *analysis.next_experiments]
        for ref in item.refs if ref not in known
    ]
    if invalid_refs:
        raise ReportError(
            "Finding/action references contain IDs not supplied in the prompt: " + ", ".join(invalid_refs)
        )
    # Configuration observations are rendered directly from the export. Reject free-form
    # setting comparisons in findings even if their cited example is valid.
    import re
    settings_words = (r"chunks?|passages?|retrieval depth|overlap|alpha|weight|search mode|"
                      r"context compression|metadata|context template|model ids?|number_of_chunks|chunk_size")
    comparison_words = r"few(?:er|est)|more|less|least|larger|smaller|higher|lower|shorter|longer|most|only|\d+"
    for item in [*analysis.what_worked, *analysis.needs_attention]:
        prose = " ".join(str(getattr(item, key, "") or "") for key in ("title", "observation", "hypothesis"))
        if (re.search(rf"\b(?:{settings_words})\b", prose, re.I)
                and re.search(rf"\b(?:{comparison_words})\b", prose, re.I)):
            raise ReportError("Use measured outcomes in findings. Configuration comparisons are rendered from structured facts.")
    candidates = {candidate.name: candidate for candidate in facts.candidates}
    for change in analysis.next_experiments:
        if change.action != "compare_parameter":
            continue
        if change.candidate not in candidates:
            raise ReportError("Parameter comparison names an unknown candidate")
        allowed = facts.allowed_parameters.get(change.parameter, [])
        if not allowed or any(value not in allowed for value in change.values):
            raise ReportError("Parameter comparison values must come from the exported search space")
        settings = candidates[change.candidate].settings
        chunking = settings.get("chunking", {})
        size = chunking.get("chunk_size")
        overlap = chunking.get("chunk_overlap")
        if change.parameter == "chunk_size" and (type(overlap) is not int or any(v <= overlap for v in change.values)):
            raise ReportError("Every proposed chunk size must exceed the candidate's recorded overlap")
        if change.parameter == "chunk_overlap" and (type(size) is not int or any(v >= size for v in change.values)):
            raise ReportError("Every proposed overlap must be smaller than the candidate's recorded chunk size")
    for fact in facts.facts:
        for ref in fact.evidence_refs:
            try:
                bundle.resolve(ref)
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                raise ReportError("A computed fact has an unresolvable evidence reference") from exc


def _text(value) -> str:
    return escape(str(value)).replace("|", "\\|").replace("`", "\\`").replace("\n", " ")


def _number(value) -> str:
    return "unavailable" if value is None else f"{value:.4f}"


def _anchor(ref: str) -> str:
    return ref.replace(":", "-")


def _score_verdict(score) -> str:
    if score is None:
        return "unranked"
    if score >= 0.8:
        return "strong"
    if score >= 0.6:
        return "moderate"
    if score >= 0.4:
        return "weak"
    return "very weak"


def _benchmark_audit_lines(audit, label: str) -> list[str]:
    lines = [f"### {label}", "", f"Dataset: **{_text(audit.dataset_profile)}**", ""]
    if audit.recommendations:
        for recommendation in audit.recommendations:
            lines.extend([
                f"**{_text(recommendation.area)}: {_text(recommendation.title)}**", "",
                f"Why: {_text(recommendation.rationale)}", "",
                f"Do this: {_text(recommendation.action)}", "",
                f"Success measure: {_text(recommendation.success_measure)}", "",
            ])
    else:
        lines.extend(["No deterministic benchmark improvement is required from the exported quality signals.", ""])
    lines.extend([
        "Question audit:", "",
        "| Question | Refs | Reference characters | Mean | Range | Issues |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for item in audit.question_audits:
        score_range = "unavailable" if item.minimum_score is None else f"{item.minimum_score:.2f}–{item.maximum_score:.2f}"
        lines.append("| " + " | ".join(_text(value) for value in [
            item.question, item.reference_answer_count, item.reference_character_count,
            _number(item.mean_score), score_range, ", ".join(item.issues) or "none",
        ]) + " |")
    lines.extend(["", f"Limitations: {' '.join(audit.limitations)}", ""])
    return lines


def _single_run_considerations(facts: RunFacts) -> list[str]:
    actions = []
    benchmark = facts.benchmark
    audit = facts.benchmark_audit
    if benchmark and benchmark.question_count < 30:
        actions.append(
            f"Add 10–20 more independent question/answer cases; the current benchmark has "
            f"{benchmark.question_count} questions."
        )
    if audit and audit.weak_reference_question_count:
        actions.append(
            f"Add 2–3 acceptable reference answers to each of the "
            f"{audit.weak_reference_question_count} weak-reference questions."
        )
    if benchmark and benchmark.uncovered_document_keys:
        actions.append(
            "Add questions that cover these source documents: "
            + ", ".join(benchmark.uncovered_document_keys)
            + "."
        )
    if audit and audit.low_score_question_count:
        actions.append(
            f"Review the {audit.low_score_question_count} questions where every candidate scores low before changing settings."
        )
    if facts.allowed_parameters.get("chunk_size"):
        leading = facts.candidates[0].name if facts.candidates else "the leading candidate"
        values = ", ".join(map(str, facts.allowed_parameters["chunk_size"][:3]))
        actions.append(
            f"Try changing `chunk_size` one value at a time from {leading}; exported search-space values include {values}."
        )
    return actions


def _comparison_considerations(comparison: RunComparison) -> list[str]:
    actions = []
    benchmark = comparison.benchmark
    if benchmark and benchmark.changed and benchmark.common_pair_count == 0:
        actions.append(
            "Rerun the unchanged baseline configurations on the comparison benchmark before judging the fixes."
        )
    if benchmark and benchmark.comparison_question_count < 30:
        actions.append(
            f"Add 10–20 more independent question/answer cases; the comparison benchmark has "
            f"{benchmark.comparison_question_count} questions."
        )
    setting_changes = [
        difference for candidate in comparison.candidates
        for difference in candidate.setting_differences
        if difference.setting_path.startswith("chunking.")
    ]
    if setting_changes:
        first = setting_changes[0]
        actions.append(
            f"Try changing `{first.setting_path}` one value at a time for {first.candidate} "
            f"({json.dumps(first.baseline_value)} → {json.dumps(first.comparison_value)}), "
            "while keeping the benchmark and all other settings fixed."
        )
    if any(candidate.objective_delta not in (None, 0) and not candidate.setting_differences
           for candidate in comparison.candidates):
        actions.append(
            "Repeat the unchanged configuration on the same benchmark to measure run-to-run variability."
        )
    if comparison.baseline_only_candidates or comparison.comparison_only_candidates:
        actions.append(
            "Export the same candidate names in both runs so every configuration can be compared."
        )
    return actions


def render_markdown(facts: RunFacts, output: Path, analysis: Analysis | None = None, *, portable=False) -> str:
    artifacts = {artifact.id: artifact for artifact in facts.artifacts}

    def source(ref):
        artifact = artifacts[ref.artifact_id]
        if portable:
            return f"{_text(artifact.path)} `{_text(ref.pointer or '/')}`"
        target = Path(facts.artifact_root) / artifact.path
        relative = quote(Path(os.path.relpath(target, output)).as_posix(), safe="/.")
        return f"[{_text(artifact.path)}](<{relative}>) `{_text(ref.pointer or '/')}`"

    def refs(items):
        return ", ".join(f"[{_text(ref)}](#{_anchor(ref)})" for ref in items)

    lines = ["# AutoRAG run analysis", "",
             f"Run: {_text(facts.run_id or Path(facts.artifact_root).name)}", "",
             "Mode: LLM explanation; semantic judgments need review." if analysis else
             "Mode: measured Ragas diagnostics." if facts.ragas else
             "Mode: facts only. No model was called and no semantic diagnosis was generated.", "",
             "## Candidate comparison", ""]
    if facts.candidates:
        lines.extend([
            f"Objective: **{_text(facts.objective_evaluator)}/{_text(facts.objective)}**, maximize. "
            "The ranking covers exported candidates with complete, consistent objective scores.", "",
        ])
        keys = list(dict.fromkeys((m.evaluator, m.name) for c in facts.candidates for m in c.metrics))
        headers = ["Candidate", "Examples", *[f"{e}/{n}" for e, n in keys], "Chunk size/overlap", "Retrieval", "Chunks"]
        lines.extend(["| " + " | ".join(_text(h) for h in headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"])
        for candidate in facts.candidates:
            chunking = candidate.settings.get("chunking", {})
            retrieval = candidate.settings.get("retrieval", {})
            metrics = {(m.evaluator, m.name): m.mean for m in candidate.metrics}
            label = candidate.name + (" (unranked)" if candidate.objective_score is None else "")
            values = [label, candidate.example_count, *[_number(metrics.get(k)) for k in keys],
                      f"{chunking.get('chunk_size', '?')}/{chunking.get('chunk_overlap', '?')}",
                      retrieval.get("search_mode", "unknown"), retrieval.get("number_of_chunks", "unknown")]
            lines.append("| " + " | ".join(_text(v) for v in values) + " |")
        lines.extend(["", "Pattern verdicts:", ""])
        for candidate in facts.candidates:
            lines.append(
                f"- **{_text(candidate.name)}**: {_score_verdict(candidate.objective_score)} "
                f"objective score ({_number(candidate.objective_score)})."
            )
        lines.append("")
    else:
        lines.extend(["No complete candidate exports are available. See recorded execution facts below.", ""])
    if facts.benchmark:
        benchmark = facts.benchmark
        lines.extend([
            "## Benchmark quality", "",
            "| Measurement | Value |",
            "| --- | --- |",
            f"| Questions | {benchmark.question_count} |",
            f"| Unique questions | {benchmark.unique_question_count} |",
            f"| Unique question/reference pairs | {benchmark.unique_question_reference_count} |",
            f"| Reference answers per question | {benchmark.reference_answer_count_min}–{benchmark.reference_answer_count_max} |",
            f"| Unique gold document keys | {benchmark.unique_gold_document_key_count} |",
            f"| Discovered source documents | {benchmark.discovered_document_count} |",
            f"| Source documents covered by benchmark | {benchmark.benchmark_covered_document_count} |",
            f"| Source documents not covered | {benchmark.uncovered_document_count} |",
            f"| Quality flags | {', '.join(benchmark.quality_flags) or 'none'} |",
            "",
        ])
        if "small_question_set" in benchmark.quality_flags:
            lines.extend([
                "The benchmark is small. Add independent questions with complete reference answers and gold document keys before treating small candidate gaps as reliable.", "",
            ])
        if "uncovered_source_documents" in benchmark.quality_flags:
            lines.extend([
                "The benchmark does not reference every discovered source document. Add questions that independently exercise the uncovered documents.", "",
            ])
    if facts.benchmark_audit:
        lines.extend(["## Dataset and benchmark action plan", ""])
        lines.extend(_benchmark_audit_lines(facts.benchmark_audit, "Current benchmark"))
        considerations = _single_run_considerations(facts)
        if considerations:
            lines.extend(["## For your consideration", "", "Actions to consider for the next run:", ""])
            for action in considerations:
                lines.append(f"- [ ] {action}")
            lines.append("")
    if facts.ragas:
        lines.extend([
            "## Independent Ragas evaluation", "",
            f"Source: **{_text(facts.ragas.source)}** {_text(facts.ragas.version)}; "
            f"model: {_text(facts.ragas.model)}. These scores are diagnostics and do not replace "
            "the exported objective.", "",
            "| Metric | Candidate | Example | Score |",
            "| --- | --- | --- | --- |",
        ])
        for result in facts.ragas.results:
            lines.append("| " + " | ".join(_text(value) for value in [
                result.metric, result.candidate,
                f"[{result.example_id}](#{_anchor(result.example_id)})",
                _number(result.score),
            ]) + " |")
        lines.extend([
            "", f"Ragas covered {len(facts.ragas.results)} metric/example checks on selected development evidence.", "",
        ])
        if facts.ragas.summaries:
            lines.extend([
                "### Ragas candidate summary", "",
                "| Metric | Candidate | Ragas mean | Exported Unitxt mean | Difference | Valid/Total |",
                "| --- | --- | --- | --- | --- | --- |",
            ])
            for summary in facts.ragas.summaries:
                lines.append("| " + " | ".join(_text(value) for value in [
                    summary.metric, summary.candidate, _number(summary.mean),
                    _number(summary.exported_mean), _number(summary.difference_from_exported),
                    f"{summary.valid_count}/{summary.total_count}",
                ]) + " |")
            lines.append("")
        if facts.ragas.diagnostics:
            lines.extend(["### Ragas diagnostics", ""])
            for diagnostic in facts.ragas.diagnostics:
                lines.append(f"- {_text(diagnostic)}")
            lines.append("")
    if analysis:
        for label, findings in [("What worked", analysis.what_worked), ("What needs attention", analysis.needs_attention)]:
            lines.extend([f"## {label}", ""])
            if not findings:
                lines.extend(["Insufficient evidence for an additional finding.", ""])
            for finding in findings:
                lines.extend([f"**{_text(finding.title)}**", "", _text(finding.observation), ""])
                if finding.hypothesis:
                    lines.extend([f"Possible explanation: {_text(finding.hypothesis)}", ""])
                lines.extend([f"Evidence: {refs(finding.refs)}", ""])
        lines.extend(["## What to try next", ""])
        for change in analysis.next_experiments:
            lines.extend([f"**{_text(change.title)}**", "", _text(change.rationale), ""])
            if change.action == "compare_parameter":
                lines.extend([f"Compare `{change.parameter}` values **{', '.join(map(str, change.values))}** "
                              f"starting from **{_text(change.candidate)}**, keeping other settings fixed.", ""])
            elif change.action == "improve_benchmark":
                lines.extend(["Improve the benchmark JSON with additional independent questions, complete reference answers, and gold document keys.", ""])
            for label, value in [("Validation", change.validation_plan), ("Success measure", change.success_measure),
                                 ("Tradeoffs", change.tradeoffs)]:
                lines.extend([f"{label}: {_text(value)}", ""])
            lines.extend([f"Evidence: {refs(change.refs)}", ""])
    lines.extend(["## Measured facts", ""])
    for fact in facts.facts:
        values = fact.values
        if fact.category == "configuration" and "settings" in values:
            values = {"candidate": values["candidate"], "duration_seconds": values["duration_seconds"]}
        lines.extend([f'<a id="{_anchor(fact.id)}"></a>', "",
                      f"**{fact.id}** — {_text(fact.observation)}", "",
                      "```json", json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False), "```", "",
                      "Source: " + "; ".join(source(ref) for ref in fact.evidence_refs[:2]), ""])
        if len(fact.evidence_refs) > 2:
            lines.extend([f"All {len(fact.evidence_refs)} source references are retained in `facts.json`.", ""])
    lines.extend(["## Selected examples", ""])
    for example in facts.examples:
        lines.extend([f'<a id="{_anchor(example.id)}"></a>', "",
                      f"**{_text(example.candidate)} — {_text(example.row.question)}**", "",
                      f"Answer: {_text(example.row.answer)}", "",
                      f"Reference: {_text(' / '.join(example.row.correct_answers))}", "",
                      f"Source: {source(example.evidence_ref)}", ""])
    lines.extend(["## Limitations", ""])
    for limitation in dict.fromkeys([*facts.limitations, *(analysis.limitations if analysis else [])]):
        lines.append(f"- {_text(limitation)}")
    return "\n".join(lines) + "\n"


def render_comparison_markdown(
    comparison: RunComparison,
    baseline_facts: RunFacts | None = None, comparison_facts: RunFacts | None = None,
) -> str:
    lines = [
        "# AutoRAG run comparison", "",
        f"Baseline: {_text(comparison.baseline_run_id or Path(comparison.baseline_root).name)}", "",
        f"Comparison: {_text(comparison.comparison_run_id or Path(comparison.comparison_root).name)}", "",
        f"Objective: **{_text(comparison.objective_evaluator)}/{_text(comparison.objective)}**, maximize.", "",
        "Mode: deterministic facts only. No model was called and no semantic diagnosis was generated.", "",
    ]
    benchmark_not_comparable = bool(
        comparison.benchmark and comparison.benchmark.changed
        and comparison.benchmark.common_pair_count == 0
    )
    if benchmark_not_comparable:
        benchmark = comparison.benchmark
        lines.extend([
            "## Comparison verdict", "",
            "**Not a valid experiment comparison.**", "",
            f"The benchmark changed from {benchmark.baseline_question_count} to "
            f"{benchmark.comparison_question_count} questions and the runs share **0** "
            "question/reference pairs. Lower scores can mean the new benchmark is harder; "
            "they do not show that your run-4 fixes made the patterns worse.", "",
            "Treat run 4 as a new baseline on the new benchmark. Rerun the unchanged run-3 "
            "configurations on this same benchmark before judging the fixes.", "",
        ])
    lines.extend(["## Candidate objective changes", ""])
    if comparison.candidates:
        lines.extend([
            "| Candidate | Baseline | Comparison | Delta | Interpretation |",
            "| --- | --- | --- | --- | --- |",
        ])
        for candidate in comparison.candidates:
            if benchmark_not_comparable and candidate.objective_delta is not None:
                interpretation = "Changed, but benchmark differs"
            elif candidate.objective_delta is None:
                interpretation = "Not comparable"
            elif candidate.objective_delta > 0:
                interpretation = "Improved"
            elif candidate.objective_delta < 0:
                interpretation = "Regressed"
            else:
                interpretation = "No change"
            lines.append("| " + " | ".join(_text(value) for value in [
                candidate.name, _number(candidate.baseline_objective_score),
                _number(candidate.comparison_objective_score), _number(candidate.objective_delta),
                interpretation,
            ]) + " |")
        lines.append("")
        lines.extend(["Pattern verdicts:", ""])
        for candidate in comparison.candidates:
            lines.append(
                f"- **{_text(candidate.name)}**: {_score_verdict(candidate.comparison_objective_score)} "
                f"comparison score ({_number(candidate.comparison_objective_score)}); "
                f"delta {_number(candidate.objective_delta)}."
                + (" This delta is not comparable because the benchmark changed." if benchmark_not_comparable else "")
            )
        lines.append("")
    else:
        lines.extend(["No candidate with the same name is present in both runs.", ""])

    if comparison.baseline_only_candidates or comparison.comparison_only_candidates:
        lines.extend([
            "Only one run contains these candidates:",
            "",
            f"- Baseline only: {', '.join(comparison.baseline_only_candidates) or 'none'}",
            f"- Comparison only: {', '.join(comparison.comparison_only_candidates) or 'none'}",
            "",
        ])

    if baseline_facts is not None and baseline_facts.benchmark_audit:
        lines.extend(["## Dataset and benchmark action plan", ""])
        lines.extend(_benchmark_audit_lines(baseline_facts.benchmark_audit, "Baseline benchmark"))
    if comparison_facts is not None and comparison_facts.benchmark_audit:
        if not (baseline_facts is not None and baseline_facts.benchmark_audit):
            lines.extend(["## Dataset and benchmark action plan", ""])
        lines.extend(_benchmark_audit_lines(comparison_facts.benchmark_audit, "Comparison benchmark"))

    metric_rows = [metric for candidate in comparison.candidates for metric in candidate.metrics]
    lines.extend(["## Metric changes", ""])
    if metric_rows:
        lines.extend([
            "| Candidate | Metric | Baseline | Comparison | Delta |",
            "| --- | --- | --- | --- | --- |",
        ])
        for metric in metric_rows:
            lines.append("| " + " | ".join(_text(value) for value in [
                metric.candidate, f"{metric.evaluator}/{metric.metric}",
                _number(metric.baseline_score), _number(metric.comparison_score), _number(metric.delta),
            ]) + " |")
        lines.append("")
    else:
        lines.extend(["No matching metric is present in both runs.", ""])

    setting_rows = [
        difference for candidate in comparison.candidates for difference in candidate.setting_differences
    ]
    lines.extend(["## Changed experiment settings", ""])
    if setting_rows:
        lines.extend(["| Candidate | Setting | Baseline | Comparison |", "| --- | --- | --- | --- |"])
        for difference in setting_rows:
            lines.append("| " + " | ".join(_text(value) for value in [
                difference.candidate, difference.setting_path,
                json.dumps(difference.baseline_value, ensure_ascii=False),
                json.dumps(difference.comparison_value, ensure_ascii=False),
            ]) + " |")
        lines.append("")
    else:
        lines.extend(["No exported candidate setting changed.", ""])

    benchmark = comparison.benchmark
    if benchmark:
        lines.extend([
            "## Benchmark comparison", "",
            "| Measurement | Baseline | Comparison |",
            "| --- | --- | --- |",
            f"| Artifact | {_text(benchmark.baseline_path or 'unavailable')} | {_text(benchmark.comparison_path or 'unavailable')} |",
            f"| SHA-256 | {_text(benchmark.baseline_sha256 or 'unavailable')} | {_text(benchmark.comparison_sha256 or 'unavailable')} |",
            f"| Changed | {'yes' if benchmark.changed else 'no'} | |",
            f"| Questions | {benchmark.baseline_question_count} | {benchmark.comparison_question_count} |",
            f"| Common question/reference pairs | {benchmark.common_pair_count} | |",
            f"| Baseline-only pairs | {benchmark.baseline_only_pair_count} | |",
            f"| Comparison-only pairs | {benchmark.comparison_only_pair_count} | |",
            f"| Quality flags | {', '.join(benchmark.baseline_quality_flags) or 'none'} | {', '.join(benchmark.comparison_quality_flags) or 'none'} |",
            "",
        ])

    lines.extend(["## For your consideration", "", "Actions to consider for the next run:", ""])
    considerations = _comparison_considerations(comparison)
    if considerations:
        for action in considerations:
            lines.append(f"- [ ] {action}")
        lines.append("")
    else:
        lines.extend(["- [ ] Review the score and setting tables above.", ""])
    if comparison.recommendations:
        lines.extend(["### Detailed reasoning", ""])
        for recommendation in comparison.recommendations:
            lines.extend([
                f"**{_text(recommendation.area)}: {_text(recommendation.title)}**", "",
                f"Why: {_text(recommendation.rationale)}", "",
                f"Do this: {_text(recommendation.validation_plan)}", "",
                f"Success measure: {_text(recommendation.success_measure)}", "",
            ])
    else:
        lines.extend(["No deterministic comparison recommendation is available. Review the score and setting tables above.", ""])

    lines.extend(["## Limitations", ""])
    for limitation in comparison.limitations:
        lines.append(f"- {_text(limitation)}")
    return "\n".join(lines) + "\n"
