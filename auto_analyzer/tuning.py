"""Read exported pattern settings and identify trials from weak development answers."""

from copy import deepcopy
import json
import re
from zipfile import ZipFile

from .diagnostics import compute_facts
from .improve import question_key
from . import source_kit
from .milvus_trials import compatible_layouts, offered_actions


METRICS = {"unitxt": {"answer_correctness", "faithfulness", "context_correctness"},
           "custom": {"overall_score"}}
PROMPT = ("Answer every part of the question using the supplied evidence. Preserve names and quantities "
          "that support the answer. If a requested detail is missing, identify that detail explicitly.")
COMPLETENESS_TRIAL = "answer-completeness"
COMPLETENESS_PROMPT = ("Answer each part of the question. When it asks how things are used or related, "
                       "explain each requested role or relationship that the passages support. "
                       "Keep the answer concise and identify any requested detail the passages do not establish.")
_COMMON_WORDS = set("the and for are was were with that this their from into more which have has its".split())


def select_winner(bundle):
    facts = compute_facts(bundle)
    best = next((c for c in facts.candidates if c.objective_score is not None), None)
    if best is None:
        raise ValueError("No pattern has a complete, consistently scored optimization objective")
    winner = next(c for c in bundle.candidates if c.pattern.name == best.name)
    validate_benchmark(bundle, winner)
    return facts, winner


def validate_benchmark(bundle, candidate):
    metrics = {(m.evaluator, m.name) for m in candidate.pattern.evaluation.metrics}
    if metrics != {(e, m) for e, names in METRICS.items() for m in names}:
        raise ValueError("Live tuning supports AI4RAG's three Unitxt metrics and their overall score")
    if (len({question_key(e.row.question) for e in candidate.examples}) != len(bundle.benchmark)
            or len(candidate.examples) != len(bundle.benchmark)
            or any(e.benchmark_ref is None or not e.gold_document_keys or not e.row.correct_answers
                   for e in candidate.examples)):
        raise ValueError("Every candidate answer must match a unique benchmark question with references and source keys")


def read_kit(bundle, winner):
    pattern_file = bundle.root / bundle.artifacts[winner.pattern_ref.artifact_id].path
    path = (pattern_file.parents[2] / "starter_kit/starter_kit.zip").resolve()
    if not path.is_relative_to(bundle.root) or not path.is_file():
        raise ValueError("The winner's starter_kit.zip is missing from the optimization export")
    with ZipFile(path) as kit:
        config = json.loads(kit.read("starter_kit/agent_config.json"))
        title = kit.read("starter_kit/README.md").decode().splitlines()[0]
    settings = winner.pattern.settings
    generation = settings["generation"]
    prompts = {"system_message": "system_message_text", "context_template": "context_template_text",
               "user_message_template": "user_message_text"}
    if (f"`{winner.pattern.name}`" not in title or config["template_id"] != winner.pattern.template_id
            or config["template_id"] != "agentic_rag" or config["vector_store"] != settings["store_binding"]
            or not config["vector_store"].get("collection_name")
            or config["generation"]["model_id"] != generation["model_id"]
            or config["embedding"]["model_id"] != settings["embedding"]["model_id"]
            or any(config["prompts"][key] != generation[field] for key, field in prompts.items())
            or any(config["generation"][key] != generation[key] for key in ("temperature", "max_completion_tokens"))
            or config["embedding"]["dimension"] != settings["embedding"]["embedding_params"]["embedding_dimension"]
            or config.get("agentic", {}) != settings.get("agentic", {})
            or any(config["retrieval"].get(k) != v for k, v in settings["retrieval"].items())):
        raise ValueError("Starter kit does not match the selected agentic pattern")
    return path, config


def _words(text):
    return {w for w in re.findall(r"[^\W_]+", text.casefold()) if len(w) > 2 or w.isdigit()} - _COMMON_WORDS


def _weak_cases(winner, traces):
    cases = []
    for e in winner.examples:
        row = e.row
        scores = {m.name: m.score for m in row.metrics}
        if any(s is None for s in scores.values()) or scores["answer_correctness"] >= 1:
            continue
        answer = _words(row.answer)
        references = [_words(ref) for ref in row.correct_answers]
        reference = max(references, key=lambda r: len(r & answer) / max(len(r), 1))
        missing = reference - answer
        if not missing:
            continue
        passages = set().union(*(_words(c.text) for c in row.answer_contexts))
        # A lexical diagnostic to propose an experiment, not a semantic label.
        present = missing & passages
        trace = traces.get((row.conversation_id, row.question), {})
        tools = trace.get("tool_execution") or {}
        searches = tools.get("retriever") if isinstance(tools, dict) else None
        cases.append({"question": row.question, "answer_correctness": scores["answer_correctness"],
                      "context_correctness": scores["context_correctness"],
                      "present": sorted(present), "absent": sorted(missing - present),
                      "follow_up_searches": len(searches) if isinstance(searches, list) else None,
                      "trial": "prompt" if len(present) * 2 >= len(missing) else "retrieval"})
    return sorted(cases, key=lambda c: c["answer_correctness"])[:6]


def make_plan(bundle, facts, winner, config, trial=None):
    from .evidence import trace_rows
    traces = trace_rows(bundle, winner)
    cases = _weak_cases(winner, traces)
    depth = config["retrieval"]["number_of_chunks"]
    larger = [n for n in facts.allowed_parameters.get("number_of_chunks", []) if n > depth]
    changes = {}
    if larger and any(c["trial"] == "retrieval" or c["context_correctness"] < 1 for c in cases):
        changes["retrieval"] = {
            "field": "retrieval.number_of_chunks", "old": depth, "new": min(larger),
            "why": "Some weak answers lack reference terms in their passages or retrieve the expected document late. "
                   "Test the next larger depth offered by this run.",
        }
    prompt = config["prompts"]["system_message"]
    if PROMPT not in prompt and any(c["trial"] == "prompt" for c in cases):
        changes["prompt"] = {
            "field": "prompts.system_message", "old": prompt, "new": prompt.rstrip() + "\n\n" + PROMPT,
            "why": "At least half of the missing reference terms already appear in the retrieved text for a weak "
                   "answer. Test an instruction to cover the requested details.",
        }
    if trial == source_kit.TRIAL:
        changes = {trial: source_kit.proposed_change()}
    elif trial is not None:
        if trial != COMPLETENESS_TRIAL:
            raise ValueError(f"Unknown controlled trial: {trial}")
        if COMPLETENESS_PROMPT in prompt:
            raise ValueError("The original kit already contains the answer-completeness instruction")
        changes = {trial: {
            "field": "prompts.system_message", "old": prompt,
            "new": prompt.rstrip() + "\n\n" + COMPLETENESS_PROMPT,
            "why": "Test whether explaining evidence-supported roles and relationships improves answer coverage "
                   "at the original retrieval depth.",
        }}
    layouts = compatible_layouts(bundle, winner) if trial is None else {}
    return {"pattern": winner.pattern.name, "source_run": bundle.run_id,
            "parent_chunking": winner.pattern.settings.get("chunking"), "milvus_layouts": layouts,
            "milvus_actions": offered_actions(config, layouts) if trial is None else {},
            "objective": facts.objective, "exported_score": next(c.objective_score for c in facts.candidates if c.name == winner.pattern.name),
            "development_questions": len(winner.examples), "evidence": cases, "changes": changes}


def changed_config(original, change):
    config = deepcopy(original)
    section, field = change["field"].split(".")
    config[section][field] = change["new"]
    if field == "rebuilt_layout":
        config[section]["collection_name"] = change["new"]["collection_name"]
    return config


def comparison(original, candidate, objective):
    cases = []
    for a, b in zip(original["cases"], candidate["cases"], strict=True):
        if any(a[k] != b[k] for k in ("question_id", "question", "ground_truths", "ground_truths_context_ids")):
            raise ValueError("Trial did not return the same benchmark questions and references")
        cases.append({"question_id": a["question_id"], "question": a["question"],
                      "metric_deltas": {k: round(b["scores"][k] - v, 4) for k, v in a["scores"].items()}, "delta": round(b["scores"][objective] - a["scores"][objective], 4)})
    before, after = original["means"], candidate["means"]
    return {"baseline": before, "candidate": after, "delta": {k: round(after[k] - v, 4) for k, v in before.items()},
            "generation_usage": {"baseline": original.get("generation_usage"), "candidate": candidate.get("generation_usage")},
            "baseline_compressions": sum(r["retrieval_trace"]["compression_used"] is True for r in original["cases"]
                                         if "retrieval_trace" in r),
            "evaluation_seeds": {"baseline": original.get("evaluation_seed"), "candidate": candidate.get("evaluation_seed")},
            "passage_tool_usage": candidate.get("passage_tool_usage", {}),
            "generation_seconds": {"baseline": original.get("generation_seconds"), "candidate": candidate.get("generation_seconds")},
            "wins": sum(c["delta"] > 0 for c in cases), "ties": sum(c["delta"] == 0 for c in cases),
            "losses": sum(c["delta"] < 0 for c in cases), "cases": cases}


def markdown(report):
    from .report import _text
    p = report["plan"]
    lines = ["# AutoRAG pattern trials", "",
             f"**{_text(p['pattern'])}** scored **{p['exported_score']:.4f}** on the exported "
             f"{_text(p['objective'])} objective ({p['development_questions']} questions).", "",
             report["status"], "",
             "Trials and finalist validation use the same experiment questions and references. "
             "Validation repeats answer generation and scoring to check whether the gain repeats on this benchmark."]
    if report.get("ragas_report"):
        lines += ["", "The optimizer received the [Ragas diagnosis](diagnosis/ragas-report.md) "
                   "with the original leaderboard before choosing its trials."]
    if len(report.get("leaderboard", [])) > 1:
        lines += ["", "## Leaderboard available to the optimizer", "",
                  "| Pattern | Exported objective | Trial eligibility |", "| --- | ---: | --- |"]
        unavailable = report.get("unavailable_parents", {})
        for row in report["leaderboard"]:
            reason = unavailable.get(row["pattern"]) or row.get("unavailable") or ", ".join(row["tools"])
            score = "—" if row["score"] is None else f"{row['score']:.4f}"
            lines.append(f"| {_text(row['pattern'])} | {score} | {_text(reason)} |")
        lines += ["", f"Original deployable winner: **{_text(report['experiment_winner'])}**."]
        if gate := report.get("validation_vs_experiment_winner"):
            objective = p["objective"]
            lines.append(f"Benchmark replay against the original winner: {gate['baseline'][objective]:.4f} → "
                         f"{gate['candidate'][objective]:.4f}.")
    lines += ["", f"## Planned changes for {_text(p['pattern'])}", ""]
    for name, change in p["changes"].items():
        new = (change["new"].removeprefix(change["old"].rstrip()).strip()
               if change["field"] == "prompts.system_message" else f"{change['old']} → {change['new']}")
        lines.append(f"- **{name.capitalize()}** · `{change['field']}` · {_text(new.rstrip('.'))}. {change['why']}")
    if not p["changes"]:
        lines.append("The weak cases and search space did not suggest a fixed trial.")
    if p.get("agent_tools"):
        lines += ["", "## Available agent tools", ""]
        for action, values in p["agent_tools"].items():
            lines.append(f"- **{action}** · {_text(', '.join(map(str, values)))}")
    if p.get("milvus_actions"):
        lines += ["", "## Available autonomous Milvus trials", ""]
        for action, offer in p["milvus_actions"].items():
            lines.append(f"- **{action}** · `{offer['field']}` · {_text(', '.join(map(str, offer['values'])))}")
        for collection, layout in p["milvus_layouts"].items():
            chunks = layout["chunking"]
            lines.append(f"- {_text(layout['pattern'])} · {_text(collection)} · {_text(chunks['method'])} "
                         f"chunks of {chunks['chunk_size']} with overlap {chunks['chunk_overlap']}.")
    lines += ["", "## Evidence from saved answers", "",
              "Missing reference terms are compared with the passages attached to the saved answer. "
              "These examples suggest tests and can include paraphrases.", ""]
    for case in p["evidence"]:
        present = ", ".join(case["present"][:5]) or "none"
        absent = ", ".join(case["absent"][:5]) or "none"
        searches = case["follow_up_searches"]
        trace = f" The trace records {searches} follow-up searches." if searches is not None else ""
        lines.append(f"- **{_text(case['question'])}** ({case['answer_correctness']:.4f} answer correctness, "
                     f"{case['context_correctness']:.4f} context correctness). "
                     f"Passages contain these missing answer terms — {_text(present)}. "
                     f"Both omit these terms — {_text(absent)}.{trace}")
    if "passage_boundaries" in p:
        boundaries = p["passage_boundaries"]
        lines += ["", "## Passage boundaries in the local export", "",
                  f"{boundaries['eligible_passages']} saved passages in the weak cases end in a colon. "
                  f"Checked {boundaries['checked_documents']} Docling documents and found "
                  f"{len(boundaries['matches'])} adjacent text blocks worth inspecting. "
                  f"{len(boundaries['unavailable_documents'])} documents were unavailable.", ""]
        for match in boundaries["matches"]:
            lines.append(f"- **{_text(match['question'])}** · passage {match['passage_rank']} · "
                         f"{_text(match['document_key'])} · {match['anchor_ref']} → {match['next_ref']}. "
                         f"Next block begins “{_text(match['preview'])}”.")
    for name, result in report["comparisons"].items():
        lines += ["", f"## {name}", "", "| Metric | Fresh baseline | Candidate | Change |",
                  "| --- | ---: | ---: | ---: |"]
        for k, delta in result["delta"].items():
            lines.append(f"| {k} | {result['baseline'][k]:.4f} | {result['candidate'][k]:.4f} | {delta:+.4f} |")
        lines += ["", f"{result['wins']} improved, {result['ties']} tied, {result['losses']} regressed.", ""]
        if reason := result.get("rejection_reason"):
            lines.append(_text(reason))
        if "delta_vs_experiment_winner" in result:
            lines.append(f"Parent **{_text(result['parent'])}**. Change against fresh "
                         f"**{_text(report['experiment_winner'])}**: {result['delta_vs_experiment_winner']:+.4f}.")
        elapsed = result.get("generation_seconds", {})
        if usage := result.get("passage_tool_usage"):
            lines.append(f"The passage tool made {usage['model_calls']} model calls and changed the passages "
                         f"returned on {usage['changed_retrievals']} retrievals.")
        if evidence := result.get("rebuild_evidence"):
            sizes = sorted({n for miss in evidence["remaining"] for n in miss["try_sizes"]})
            lines.append(f"The rebuild retrieved previously missing reference wording on "
                         f"{len(evidence['recovered'])} development questions. "
                         f"Chunk sizes suggested by remaining passage misses: {', '.join(map(str, sizes)) or 'none'}.")
        if elapsed.get("baseline") is not None and elapsed.get("candidate") is not None:
            lines.append(f"Retrieval and answer generation took {elapsed['baseline']:.1f}s for the baseline "
                         f"and {elapsed['candidate']:.1f}s for the challenger.")
        if "questions_with_completed_passages" in result:
            used = result["questions_with_completed_passages"]
            lines.append(f"The reader received a completed source passage on {used} questions.")
            if used:
                lines.append(f"Mean objective change on those questions was {result['delta_on_those_questions']:+.4f}.")
            lines.append("")
        ordered = sorted(result["cases"], key=lambda c: c["delta"])
        for c in [x for x in ordered[:1] if x["delta"] < 0] + [x for x in ordered[-1:] if x["delta"] > 0]:
            lines.append(f"- {_text(c['question'])} ({c['delta']:+.4f})")
    if report.get("kit"):
        lines += ["", f"[Download the returned kit]({report['kit']})"]
    if report.get("trials"):
        lines += ["", "## Evaluated changes", ""]
        for trial in report["trials"]:
            change = trial["change"]
            lines.append(f"- **{_text(trial['name'])}** · {_text(trial['parent'])} · `{change['field']}` · "
                         f"{_text(change['why'])}")
            if trial['parent'] not in report.get("unavailable_parents", {}):
                lines[-1] += f" [Configuration](patterns/{trial['name']}/agent_config.json)"
            if trial.get("skipped"):
                lines.append(f"  Skipped · {_text(trial['skipped'])}")
            if metric := change.get("preserve_metric"):
                lines.append(f"  Required on both passes: {_text(metric)} must match or exceed the fresh parent.")
    if report.get("stop_reason"):
        lines += ["", f"Optimizer stopped. {_text(report['stop_reason'])}"]
    lines += ["", "[Combined leaderboard](leaderboard.html)"]
    return "\n".join(lines) + "\n"
