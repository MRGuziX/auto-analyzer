"""Diagnose the exported leaderboard before choosing optimizer trials."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from .artifacts import load_bundle
from .config import settings_from_values
from .diagnostics import compute_facts, config_facts, metric_value
from .evidence import corpus_spans, locations, trace_rows
from .improve import write_json
from .llm import LLMError, explain
from .ragas import RagasError, append_ragas_facts, evaluate_ragas
from .report import render_markdown


REPORT_FILES = ("ragas-report.json", "ragas-report.md", "facts.json")


def grounded_analysis(analysis, evaluation):
    """Use the model's evidence selection and typed action; publish factual claims from measurements."""
    checks = [r for r in evaluation.results if r.score is not None]
    updates = {}
    for field, select in (("what_worked", max), ("needs_attention", min)):
        item = getattr(analysis, field)[0]
        cited = [r for r in checks if r.example_id in item.refs]
        check = select(cited or checks, key=lambda r: r.score)
        interpretation = {"context_recall": "coverage of the reference by the retrieved passages",
                          "faithfulness": "support for the answer in the retrieved passages"}[check.metric]
        updates[field] = [item.model_copy(update={
            "title": f"{check.candidate} · sampled {check.metric.replace('_', ' ')}",
            "observation": f"Ragas scored {interpretation} at {check.score:.4f} for this example.",
            "refs": [check.example_id], "hypothesis": None})]
    action = analysis.next_experiments[0]
    proposed = {
        "compare_parameter": "Compare the specified values from the exported search space.",
        "improve_benchmark": "Review question coverage and acceptable reference formulations.",
        "review_evaluation": "Review low-scoring answers against their passages and references.",
        "gather_evidence": "Locate the missing evidence before choosing a change.",
    }[action.action]
    updates["next_experiments"] = [action.model_copy(update={
        "title": proposed, "rationale": "The sampled judgments cover one weak answer per scorable pattern.",
        "validation_plan": "Inspect all-question evidence counts and compare fresh paired results.",
        "success_measure": "Record the objective change, question regressions and cost.",
        "tradeoffs": "A repeated benchmark gain still needs evaluation on unseen questions."})]
    updates["limitations"] = ["Sampling and evaluator differences limit comparisons with full-run Unitxt scores."]
    return analysis.model_copy(update=updates)


def diagnose(bundle, facts, values, output):
    """Score one weak, benchmark-matched answer per pattern and preserve its evidence."""
    objective = (facts.objective, facts.objective_evaluator)
    selected, missing = [], []
    for candidate in bundle.candidates:
        scored = []
        for example in candidate.examples:
            row = example.row
            score = metric_value(example, objective)
            if (score is not None and example.benchmark_ref and row.answer.strip()
                    and any(s.strip() for s in row.correct_answers) and any(c.text.strip() for c in row.answer_contexts)):
                scored.append((score, example.record_index, example))
        if scored:
            selected.append(min(scored, key=lambda item: item[:2])[2])
        else:
            missing.append(candidate.pattern.name)
    if not selected:
        raise RagasError("No leaderboard pattern has a scored benchmark answer with references and retrieved passages")

    winner = next((c for c in facts.candidates if c.objective_score is not None), None)
    if winner is None:
        raise RagasError("The leaderboard has no consistently scored winner")
    model = values.get("ANALYZER_MODEL") or winner.settings["generation"]["model_id"]
    settings = settings_from_values(dict(values, ANALYZER_MODEL=model))
    # Score the selected examples first and retain the others for citations in the explanation.
    ids = {e.id for e in selected}
    facts = facts.model_copy(update={"facts": list(facts.facts), "limitations": list(facts.limitations)})
    facts.examples = selected + [e for e in facts.examples if e.id not in ids]
    evaluation = evaluate_ragas(facts, settings, limit=len(selected))
    if not any(r.score is not None for r in evaluation.results):
        raise RagasError("Ragas returned no usable scores for the leaderboard")
    append_ragas_facts(facts, evaluation)
    sampling = "One lowest-scoring benchmark answer with references and passages per pattern, by experiment objective."
    facts.limitations.append(sampling)
    if missing:
        facts.limitations.append("No scorable example for: " + ", ".join(missing))
    analysis, provenance = None, None
    try:
        analysis, provenance = explain(facts, bundle, settings)
        analysis = grounded_analysis(analysis, evaluation)
    except LLMError:
        # The independent measurements are useful even if the narrative cannot be generated.
        facts.limitations.append("The model-written explanation was unavailable. Use the measured Ragas results.")

    corpus = corpus_spans(bundle)
    evidence = {c.pattern.name: locations(c, trace_rows(bundle, c), corpus) for c in bundle.candidates}
    stages = {status["component_id"]: {s["id"]: s["status"]["state"] for s in status["stages"]}
              for _, status in bundle.statuses if status["component_id"] != "analyze_experiment"}
    report = {
        "grounded_narrative": True, "config_facts": config_facts(facts.candidates), "upstream_stages": stages, "evidence_location": evidence,
        "run_id": bundle.run_id, "artifact_ids": sorted(bundle.artifacts),
        "sampling": sampling, "patterns_without_samples": missing,
        "ragas": evaluation.model_dump(mode="json"),
        "analysis": analysis.model_dump(mode="json") if analysis else None, "provenance": provenance,
    }
    output.mkdir(parents=True, exist_ok=True)
    facts.artifact_root = "run"
    write_json(output / "facts.json", facts.model_dump(mode="json"))
    write_json(output / "ragas-report.json", report)
    (output / "ragas-report.md").write_text(render_markdown(facts, output, analysis, portable=True))
    return report


def load_diagnosis(archive, bundle, output):
    """Copy the launcher's report into this trial's results and verify the export it describes."""
    with ZipFile(archive) as stream:
        report = json.loads(stream.read("ragas-report.json"))
        if report["artifact_ids"] != sorted(bundle.artifacts) or report["run_id"] != bundle.run_id:
            raise ValueError("The Ragas report was generated from a different experiment export")
        output.mkdir(parents=True, exist_ok=True)
        for name in REPORT_FILES:
            with stream.open(name) as src, (output / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return report


def agent_evidence(report):
    """Pass measured signals and counts. Human-facing narrative can quote benchmark answers."""
    ragas = report["ragas"]
    checks = [{k: r[k] for k in ("example_id", "candidate", "metric", "score")} for r in ragas["results"]]
    return {"sampling": report["sampling"], "patterns_without_samples": report["patterns_without_samples"], "checks": checks,
            "analysis": report.get("analysis") if report.get("grounded_narrative") else None,
            "model": ragas["model"], "summaries": ragas["summaries"], "diagnostics": ragas["diagnostics"],
            "limitations": ragas["limitations"], "config_facts": report.get("config_facts", {}),
            "evidence_location": {k: v["summary"] for k, v in report.get("evidence_location", {}).items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        with tarfile.open(args.inputs, "r:gz") as archive:
            for member in archive:
                parts = Path(member.name).parts
                # Read scoring inputs, archived retrieval traces and source text for lexical evidence routing.
                if (parts[:1] == ("run",) and member.isfile()
                        and (("extracted_text" in parts and member.name.endswith(".json")) or member.name.rsplit("/", 1)[-1] in {
                            "pattern.json", "evaluation_results.json", "test_data", "documents_descriptor.json",
                            "search_space_report", "component_status.json", "component_stage_map.json", "conversations.json"})):
                    archive.extract(member, root, filter="data")
        bundle = load_bundle(root / "run")
        report_dir = root / "diagnosis"
        report = diagnose(bundle, compute_facts(bundle), os.environ, report_dir)
        with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as stream:
            for name in REPORT_FILES:
                stream.write(report_dir / name, name)
        results = report["ragas"]["results"]
        print(f"Ragas report ready: {len(results)} metric checks across "
              f"{len({r['candidate'] for r in results})} patterns.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
