"""Deterministic facts and representative examples, independent of model calls."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from .artifacts import ArtifactError, Bundle, child_ref, example_key
from .schemas import (
    BenchmarkAudit, BenchmarkQuestionAudit, BenchmarkRecommendation, BenchmarkSummary,
    CandidateSummary, Example, Fact, MetricSummary, RunFacts,
)

# Direction is explicit for the metrics this POC understands, not guessed from sign.
MAXIMIZE = {
    "answer_correctness", "faithfulness", "context_correctness", "overall_score",
    "answer_relevancy", "answer_relevance", "context_precision", "context_recall",
}
PARAMETERS = ("chunk_size", "chunk_overlap", "number_of_chunks")
SETTING_SECTIONS = ("chunking", "embedding", "retrieval", "generation", "agentic")


CONFIG_PATHS = {
    "chunking": ("chunk_size", "chunk_overlap", "include_metadata"),
    "retrieval": ("number_of_chunks", "ranker_alpha", "ranker_strategy", "search_mode"),
    "agentic": ("enable_context_compression",),
    "generation": ("context_template_text", "model_id"),
    "embedding": ("model_id",),
}


def config_facts(candidates):
    fields = {}
    for section, keys in CONFIG_PATHS.items():
        for key in keys:
            values = {c.name: c.settings.get(section, {}).get(key) for c in sorted(candidates, key=lambda c: c.name)}
            missing = sorted(c.name for c in candidates if key not in c.settings.get(section, {}))
            recorded = [v for k, v in values.items() if k not in missing]
            differs = bool(recorded) and (bool(missing) or any(v != recorded[0] for v in recorded))
            fields[f"{section}.{key}"] = {"values": values, "differs": differs}
            if missing:
                fields[f"{section}.{key}"]["unrecorded"] = missing
    return fields


def metric_value(example: Example, objective: tuple[str, str]) -> float | None:
    return next((m.score for m in example.row.metrics if (m.name, m.evaluator) == objective), None)


def _benchmark_summary(rows, discovered_document_keys=None) -> BenchmarkSummary:
    discovered_document_keys = discovered_document_keys or []
    if not rows:
        return BenchmarkSummary(
            question_count=0, unique_question_count=0, unique_question_reference_count=0,
            duplicate_question_count=0, duplicate_question_reference_count=0,
            missing_reference_answer_count=0, missing_gold_document_key_count=0,
            single_reference_answer_count=0, repeated_reference_answer_count=0,
            reference_answer_count_min=0, reference_answer_count_max=0,
            reference_answer_count_mean=0, reference_character_min=0,
            reference_character_mean=0, unique_gold_document_key_count=0,
            discovered_document_count=len(discovered_document_keys),
            benchmark_covered_document_count=0, uncovered_document_count=0,
            uncovered_document_keys=[],
            quality_flags=["empty_benchmark"],
        )
    question_counts = Counter(row.question for row in rows)
    pair_counts = Counter(example_key(row) for row in rows)
    reference_counts = [len(row.correct_answers) for row in rows]
    reference_text_lengths = [len(" / ".join(row.correct_answers)) for row in rows]
    answer_counts = Counter(" / ".join(row.correct_answers) for row in rows if row.correct_answers)
    gold_keys = {key for row in rows for key in row.correct_answer_document_keys}
    uncovered_document_keys = sorted(set(discovered_document_keys) - gold_keys)
    summary = BenchmarkSummary(
        question_count=len(rows),
        unique_question_count=len(question_counts),
        unique_question_reference_count=len(pair_counts),
        duplicate_question_count=sum(count - 1 for count in question_counts.values() if count > 1),
        duplicate_question_reference_count=sum(count - 1 for count in pair_counts.values() if count > 1),
        missing_reference_answer_count=sum(not row.correct_answers for row in rows),
        missing_gold_document_key_count=sum(not row.correct_answer_document_keys for row in rows),
        single_reference_answer_count=sum(count == 1 for count in reference_counts),
        repeated_reference_answer_count=sum(count - 1 for count in answer_counts.values() if count > 1),
        reference_answer_count_min=min(reference_counts),
        reference_answer_count_max=max(reference_counts),
        reference_answer_count_mean=mean(reference_counts),
        reference_character_min=min(reference_text_lengths),
        reference_character_mean=mean(reference_text_lengths),
        unique_gold_document_key_count=len(gold_keys),
        discovered_document_count=len(discovered_document_keys),
        benchmark_covered_document_count=len(set(discovered_document_keys) & gold_keys),
        uncovered_document_count=len(uncovered_document_keys),
        uncovered_document_keys=uncovered_document_keys,
    )
    flags = []
    if summary.unique_question_reference_count < 30:
        flags.append("small_question_set")
    if summary.duplicate_question_count:
        flags.append("duplicate_questions")
    if summary.duplicate_question_reference_count:
        flags.append("duplicate_question_reference_pairs")
    if summary.missing_reference_answer_count:
        flags.append("missing_reference_answers")
    if summary.missing_gold_document_key_count:
        flags.append("missing_gold_document_keys")
    if summary.single_reference_answer_count == summary.question_count:
        flags.append("only_single_reference_answers")
    if summary.repeated_reference_answer_count:
        flags.append("repeated_reference_answers")
    if summary.reference_character_mean < 20:
        flags.append("very_short_reference_answers")
    if uncovered_document_keys:
        flags.append("uncovered_source_documents")
    summary.quality_flags = flags
    return summary


def _select_examples(bundle: Bundle, ranked: list[CandidateSummary], objective) -> list[Example]:
    candidates = {c.pattern.name: c for c in bundle.candidates}
    selected: list[Example] = []

    def add(example):
        if example is not None and example.id not in {e.id for e in selected}:
            selected.append(example)

    def match(name, example):
        matches = [e for e in candidates[name].examples if example_key(e.row) == example_key(example.row)]
        own = [e for e in candidates[example.candidate].examples if example_key(e.row) == example_key(example.row)]
        return matches[0] if len(matches) == len(own) == 1 else None

    scored = [e for c in bundle.candidates for e in c.examples
              if objective and metric_value(e, objective) is not None]
    if not scored:
        return [e for c in bundle.candidates for e in c.examples][:6]
    weakest = min(scored, key=lambda e: (metric_value(e, objective), e.id))
    add(weakest)
    for candidate in ranked[:2]:
        add(match(candidate.name, weakest))
    groups = defaultdict(list)
    for candidate in bundle.candidates:
        counts = Counter(example_key(e.row) for e in candidate.examples)
        for example in candidate.examples:
            if counts[example_key(example.row)] == 1 and metric_value(example, objective) is not None:
                groups[example_key(example.row)].append(example)
    groups = [group for group in groups.values() if len(group) >= 2]
    if groups:
        group = max(groups, key=lambda g: max(metric_value(e, objective) for e in g)
                    - min(metric_value(e, objective) for e in g))
        add(min(group, key=lambda e: metric_value(e, objective)))
        add(max(group, key=lambda e: metric_value(e, objective)))
    add(max(scored, key=lambda e: (metric_value(e, objective), e.id)))
    return selected[:6]


def _benchmark_audit(
    bundle: Bundle, objective: tuple[str, str] | None, summary: BenchmarkSummary,
) -> BenchmarkAudit:
    rows_by_key = {example_key(row): row for row in bundle.benchmark}
    scores_by_key = defaultdict(dict)
    for candidate in bundle.candidates:
        for example in candidate.examples:
            key = example_key(example.row)
            if key in rows_by_key and objective is not None:
                scores_by_key[key][candidate.pattern.name] = metric_value(example, objective)

    audits = []
    for row in bundle.benchmark:
        key = example_key(row)
        scores = scores_by_key.get(key, {})
        valid_scores = [score for score in scores.values() if score is not None]
        word_count = len(row.question.split())
        reference_character_count = len(" / ".join(row.correct_answers))
        low_complexity = word_count <= 5 and reference_character_count < 120
        issues = []
        if len(row.correct_answers) < 2:
            issues.append("single_or_missing_reference_answer")
        if reference_character_count < 40:
            issues.append("very_short_reference_answer")
        if not row.correct_answer_document_keys:
            issues.append("missing_gold_document_key")
        if low_complexity:
            issues.append("low_complexity_question")
        if valid_scores and max(valid_scores) < 0.6 and mean(valid_scores) < 0.4:
            issues.append("all_candidates_score_low")
        if len(valid_scores) >= 2 and max(valid_scores) - min(valid_scores) < 0.1:
            issues.append("non_discriminating_question")
        audits.append(BenchmarkQuestionAudit(
            question=row.question, question_word_count=word_count,
            reference_answer_count=len(row.correct_answers),
            reference_character_count=reference_character_count,
            gold_document_keys=row.correct_answer_document_keys,
            candidate_scores=scores,
            mean_score=mean(valid_scores) if valid_scores else None,
            minimum_score=min(valid_scores) if valid_scores else None,
            maximum_score=max(valid_scores) if valid_scores else None,
            score_spread=max(valid_scores) - min(valid_scores) if len(valid_scores) > 1 else None,
            is_low_complexity=low_complexity, issues=issues,
        ))

    recommendations = []
    if summary.question_count < 30:
        recommendations.append(BenchmarkRecommendation(
            area="dataset_size", title="Grow the benchmark before tuning patterns",
            rationale=f"The benchmark has only {summary.question_count} questions, so small score differences are not reliable.",
            action=f"Add at least {30 - summary.question_count} independent questions covering distinct facts, sections, and answer formulations.",
            success_measure="At least 30 unique question/reference pairs with no duplicate questions or references.",
        ))
    low_complexity_count = sum(item.is_low_complexity for item in audits)
    if low_complexity_count and low_complexity_count >= len(audits) / 2:
        recommendations.append(BenchmarkRecommendation(
            area="question_complexity", title="Add harder, more realistic questions",
            rationale=f"{low_complexity_count} of {len(audits)} questions are short lookup-style questions with short references.",
            action="Add multi-step, comparison, edge-case, negation, and 'why/how' questions that require combining information from multiple passages.",
            success_measure="At least half of questions require multi-step reasoning or synthesis, and each has a complete reference answer.",
        ))
    weak_references = sum(
        item.reference_answer_count < 2 or item.reference_character_count < 40
        for item in audits
    )
    if weak_references:
        recommendations.append(BenchmarkRecommendation(
            area="references", title="Strengthen reference answers",
            rationale=f"{weak_references} questions have only one reference or a very short reference answer.",
            action="For each weak question, add 2-3 acceptable formulations, required details, and unacceptable-answer notes where useful.",
            success_measure="Every question has at least two distinct references long enough to define a complete correct answer.",
        ))
    if summary.uncovered_document_keys:
        recommendations.append(BenchmarkRecommendation(
            area="coverage", title="Cover uncovered source documents",
            rationale=f"{len(summary.uncovered_document_keys)} discovered documents are not referenced by benchmark gold keys.",
            action=f"Add questions for: {', '.join(summary.uncovered_document_keys)}.",
            success_measure="Every important discovered source document is exercised by at least one independent benchmark question.",
        ))
    low_score_questions = [item for item in audits if "all_candidates_score_low" in item.issues]
    if low_score_questions:
        recommendations.append(BenchmarkRecommendation(
            area="evaluation", title="Audit questions where every pattern fails",
            rationale=f"{len(low_score_questions)} questions score low for every candidate, which can indicate missing data, weak references, language mismatch, or evaluator problems.",
            action="Manually review these questions, references, retrieved chunks, and answers before changing retrieval or generation settings.",
            success_measure="Each low-scoring question is either corrected in the benchmark or explained by a specific retrieval/generation failure.",
        ))
    if summary.missing_gold_document_key_count:
        recommendations.append(BenchmarkRecommendation(
            area="coverage", title="Add missing gold document keys",
            rationale=f"{summary.missing_gold_document_key_count} questions have no gold document key.",
            action="Map every benchmark question to the source documents that contain the answer.",
            success_measure="Every question has at least one gold document key and all important sources are covered.",
        ))

    profile = (
        f"{summary.question_count} questions; {summary.unique_question_reference_count} unique "
        f"question/reference pairs; {summary.reference_answer_count_mean:.1f} references per question; "
        f"mean reference length {summary.reference_character_mean:.0f} characters; "
        f"{summary.benchmark_covered_document_count}/{summary.discovered_document_count} discovered documents covered."
    )
    return BenchmarkAudit(
        dataset_profile=profile, question_audits=audits,
        low_complexity_question_count=low_complexity_count,
        weak_reference_question_count=weak_references,
        low_score_question_count=len(low_score_questions),
        non_discriminating_question_count=sum("non_discriminating_question" in item.issues for item in audits),
        recommendations=recommendations[:5],
        limitations=[
            "Low-complexity detection is a deterministic heuristic based on question length, reference length, and reference count.",
            "Question audits describe benchmark quality; they do not prove that any candidate or evaluator is correct.",
        ],
    )


def compute_facts(bundle: Bundle) -> RunFacts:
    facts: list[Fact] = []
    limitations = list(bundle.limitations)

    def add(category, observation, values, refs):
        fact = Fact(id=f"fact:{len(facts) + 1}", category=category,
                    observation=observation, values=values, evidence_refs=refs)
        for ref in refs:
            bundle.resolve(ref)
        facts.append(fact)

    for ref, status in bundle.statuses:
        stages = [{"id": s["id"], "state": s["status"]["state"],
                   **{key: s["status"][key] for key in ("message", "error", "reason")
                      if key in s["status"]}} for s in status["stages"]]
        add("execution", f"Recorded stages for {status['component_id']}.", {"stages": stages},
            [child_ref(ref, "/stages")])
        for index, stage in enumerate(status["stages"]):
            metrics = stage.get("metrics", {})
            extraction = {k: metrics[k] for k in ("documents_total", "documents_processed", "documents_failed")
                          if k in metrics}
            if extraction:
                add("execution", "Recorded document extraction counts.", extraction,
                    [child_ref(ref, f"/stages/{index}/metrics")])
    limitations.append("Stage records are not an authoritative pipeline terminal-state response.")

    benchmark = _benchmark_summary(bundle.benchmark, bundle.discovered_document_keys) if bundle.benchmark else None
    if benchmark is not None and bundle.benchmark_ref is not None:
        benchmark_refs = [bundle.benchmark_ref]
        if bundle.discovered_documents_ref is not None:
            benchmark_refs.append(bundle.discovered_documents_ref)
        add("benchmark", "Quality and coverage measurements for the exported benchmark.", benchmark.model_dump(),
            benchmark_refs)
        if "small_question_set" in benchmark.quality_flags:
            limitations.append(
                f"Benchmark has only {benchmark.unique_question_reference_count} unique question/reference pairs; add diverse questions before interpreting small candidate gaps."
            )
        for flag, label in [
            ("duplicate_questions", "duplicate questions"),
            ("duplicate_question_reference_pairs", "duplicate question/reference pairs"),
            ("missing_reference_answers", "questions without reference answers"),
            ("missing_gold_document_keys", "questions without gold document keys"),
            ("repeated_reference_answers", "repeated reference answers"),
            ("uncovered_source_documents", "source documents not referenced by benchmark gold keys"),
        ]:
            if flag in benchmark.quality_flags:
                limitations.append(f"Benchmark contains {label}.")

    objective = None
    for candidate in bundle.candidates:
        marked = [m for m in candidate.pattern.evaluation.metrics if m.optimization_metric]
        if len(marked) != 1:
            raise ArtifactError(f"{candidate.pattern.name} must mark exactly one optimization metric")
        key = (marked[0].name, marked[0].evaluator)
        if key[0] not in MAXIMIZE:
            raise ArtifactError(f"Objective direction is unsupported for metric {key[0]}")
        if objective is not None and objective != key:
            raise ArtifactError("Candidates declare inconsistent optimization metrics/evaluators")
        objective = key

    summaries = []
    for candidate in bundle.candidates:
        pattern = candidate.pattern
        metrics = []
        objective_consistent = None
        for index, aggregate in enumerate(pattern.evaluation.metrics):
            key = aggregate.name, aggregate.evaluator
            values = [metric_value(e, key) for e in candidate.examples]
            valid = [value for value in values if value is not None]
            recomputed = mean(valid) if valid else None
            recorded = aggregate.scores.mean
            # AI4RAG rounds the aggregate and the individual scores independently
            # to four decimal places. Each rounding can contribute half a unit.
            consistent = None if recorded is None or recomputed is None else abs(recorded - recomputed) <= 1e-4 + 1e-12
            if key == objective:
                objective_consistent = consistent
            metrics.append(MetricSummary(
                name=key[0], evaluator=key[1], mean=recorded, recomputed_mean=recomputed,
                valid_count=len(valid), total_count=len(values),
                ci_low=aggregate.scores.ci_low, ci_high=aggregate.scores.ci_high,
            ))
            refs = [child_ref(candidate.pattern_ref, f"/evaluation/metrics/{index}")]
            if candidate.examples:
                refs.append(child_ref(candidate.examples[0].evidence_ref, "/metrics"))
            add("evaluation", f"{pattern.name}: {key[1]}/{key[0]} aggregate check.", {
                "candidate": pattern.name, "metric": key[0], "evaluator": key[1],
                "recorded_mean": recorded, "recomputed_mean": recomputed,
                "valid_count": len(valid), "total_count": len(values), "consistent_with_rounding": consistent,
            }, refs + [child_ref(e.evidence_ref, "/metrics") for e in candidate.examples[1:]])
            if len(valid) != len(values) or not valid:
                limitations.append(f"{pattern.name}: {key[1]}/{key[0]} has {len(valid)}/{len(values)} valid scores.")
            if consistent is False:
                limitations.append(f"{pattern.name}: {key[1]}/{key[0]} aggregate disagrees with per-example mean.")
        score = next((m.mean for m in metrics if (m.name, m.evaluator) == objective), None)
        objective_summary = next((m for m in metrics if (m.name, m.evaluator) == objective), None)
        if objective_summary and (objective_summary.valid_count != objective_summary.total_count
                                  or objective_summary.valid_count == 0):
            score = None
            limitations.append(f"{pattern.name} excluded from ranking because objective scores are incomplete.")
        if score is not None and objective_consistent is False:
            score = None
            limitations.append(f"{pattern.name} excluded from ranking because its objective mean is inconsistent.")
        settings = {section: pattern.settings[section] for section in SETTING_SECTIONS
                    if section in pattern.settings}
        summaries.append(CandidateSummary(
            name=pattern.name, settings=settings, objective_score=score,
            example_count=len(candidate.examples), metrics=metrics, duration_seconds=pattern.duration_seconds,
        ))
        add("configuration", f"Recorded settings for {pattern.name}.", {
            "candidate": pattern.name, "settings": settings, "duration_seconds": pattern.duration_seconds,
        }, [candidate.pattern_ref])
        duplicates = Counter(example_key(e.row) for e in candidate.examples)
        if any(n > 1 for n in duplicates.values()):
            limitations.append(f"{pattern.name}: duplicate question/reference tuples excluded from matched comparisons.")

    # The producer builds the starter kit from its first ranked pattern, including on score ties.
    ranks = {c.pattern.name: c.pattern.rank for c in bundle.candidates}
    summaries.sort(key=lambda c: (c.objective_score is None, -(c.objective_score or 0),
                                  ranks[c.name] is None, ranks[c.name] or 0, c.name))
    ranked = [c for c in summaries if c.objective_score is not None]
    if ranked:
        first = ranked[0]
        gap = round(first.objective_score - ranked[1].objective_score, 8) if len(ranked) > 1 else None
        add("selection", "Ranking of exported candidates by the marked maximization objective.", {
            "metric": objective[0], "evaluator": objective[1], "direction": "maximize",
            "leading_candidate": first.name, "score": first.objective_score,
            "runner_up": ranked[1].name if len(ranked) > 1 else None, "gap": gap,
            "ranking": [c.name for c in ranked], "example_count": first.example_count,
        }, [candidate.pattern_ref for candidate in bundle.candidates])
    elif bundle.candidates:
        limitations.append("No candidate has complete, consistent objective scores; no winner is inferred.")

    candidates_by_name = {c.pattern.name: c for c in bundle.candidates}
    for left, right in combinations(ranked, 2):
        lrows = candidates_by_name[left.name].examples
        rrows = candidates_by_name[right.name].examples
        lc = Counter(example_key(e.row) for e in lrows)
        rc = Counter(example_key(e.row) for e in rrows)
        matched = sum(lc[k] == rc[k] == 1 for k in lc.keys() & rc.keys())
        if matched != len(lrows) or matched != len(rrows):
            limitations.append(f"{left.name}/{right.name}: only {matched} uniquely matched examples; candidate means may cover different samples.")

    examples = _select_examples(bundle, ranked, objective)
    for example in examples:
        contexts = example.row.answer_contexts
        gold = example.gold_document_keys
        positions = [i for i, c in enumerate(contexts, 1) if gold and c.document_key in gold]
        refs = [example.evidence_ref]
        if example.benchmark_ref:
            refs.append(example.benchmark_ref)
        add("example", f"Selected answer and retrieved passages for {example.candidate}.", {
            "example_id": example.id, "candidate": example.candidate,
            "objective_score": metric_value(example, objective) if objective else None,
            "passage_count": len(contexts), "context_characters": sum(len(c.text) for c in contexts),
            "expected_document_ranks": positions if gold is not None else None,
        }, refs)

    allowed = {}
    for key in PARAMETERS:
        values = bundle.search_space.get(key, [])
        if isinstance(values, list):
            valid = [v for v in values if type(v) is int and (v >= 0 if key == "chunk_overlap" else v > 0)]
            if valid:
                allowed[key] = sorted(set(valid))
    if allowed and bundle.search_ref:
        add("configuration", "Parameter values offered by this run's exported search space.",
            {"allowed_parameters": allowed}, [bundle.search_ref])
    limitations.extend([
        "Scores are measurements, not validated root causes; no follow-up experiments have been run.",
        "Exported interval methods and producer/model revisions are unknown unless recorded in source artifacts.",
        "Duration fields describe candidate evaluation, not per-question serving latency or resource cost.",
        "Document-key matches do not establish that a retrieved passage contains all needed answer facts.",
        "These optimization examples are development/selection evidence, not an untouched final evaluation set.",
    ])
    return RunFacts(
        artifact_root=str(bundle.root), run_id=bundle.run_id,
        objective=objective[0] if objective else None,
        objective_evaluator=objective[1] if objective else None,
        objective_direction="maximize" if objective else None, candidates=summaries, facts=facts,
        examples=examples, total_examples=sum(len(c.examples) for c in bundle.candidates),
        artifacts=list(bundle.artifacts.values()), allowed_parameters=allowed,
        limitations=list(dict.fromkeys(limitations)),
        benchmark=benchmark,
        benchmark_audit=_benchmark_audit(bundle, objective, benchmark) if benchmark is not None else None,
    )
