"""Evaluate the exported agent and one proposed index on fresh questions."""

import argparse
import json
from pathlib import Path
import sys

from pydantic import TypeAdapter

from .improve import paired_report, question_key
from .schemas import BenchmarkRow
from .session_index import lookup
from .trial_runtime import _agent, _generate


def evaluate(experiment, variant, create_agent=_agent):
    replay = json.loads((experiment / "replay.json").read_text())
    used = {question_key(c["question"]) for c in replay["cases"]}
    rows = TypeAdapter(list[BenchmarkRow]).validate_json((experiment / "holdout.json").read_bytes())
    keys = {question_key(row.question) for row in rows}
    if not rows or len(keys) != len(rows) or used.intersection(keys):
        raise ValueError("Holdout questions must be unique, nonempty and absent from the source run")
    for row in rows:
        if (not row.correct_answers or not row.correct_answer_document_keys or
                set(row.correct_answer_document_keys) - replay["documents_sha256"].keys()):
            raise ValueError("Holdout references must include answers and the original document keys")
    baseline = create_agent(experiment / "baseline-agent_config.json")
    candidate = create_agent(experiment / "native-agent_config.json") if variant == "native" else None
    before, after, routes = [], [], []
    for i, row in enumerate(rows):
        gold = dict(question=row.question, question_id=str(i), ground_truths=row.correct_answers,
                    ground_truths_context_ids=row.correct_answer_document_keys)
        original = _generate(baseline, row.question)
        if candidate is not None:
            answer = _generate(candidate, row.question)
            route = "native_index"
        else:
            hit = lookup(experiment / "sessions.sqlite", row.question)
            answer = dict(answer=hit.answer, contexts=[hit.context], context_ids=[hit.document_key]) if hit else original
            route = hit.title if hit else "original_agent"
        before.append(dict(gold, **original))
        after.append(dict(gold, **answer))
        routes.append(route)
    report = paired_report(before, after, routes)
    report.update(mode="fresh_holdout", variant=variant, pattern=replay["pattern"], source_run=replay["run_id"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True, help="Output directory from improve")
    parser.add_argument("--variant", choices=("sessions", "native"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New paired-result JSON file")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("Choose a new output file for this paired evaluation")
        report = evaluate(args.experiment, args.variant)
        result = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        with args.output.open("x") as stream:
            stream.write(result + "\n")
    except ImportError as exc:
        print(f"Use the starter kit environment with AI4RAG installed ({exc}).", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Holdout overall_score: {report['baseline']['overall_score']} -> {report['candidate']['overall_score']}")
    return 0
