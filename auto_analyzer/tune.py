"""Try one change at a time on the best pattern from a local AutoRAG export."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from dotenv import dotenv_values

from .artifacts import load_bundle
from .improve import _holdout, write_json
from .leaderboard import write_leaderboard
from .optimizer import MAX_TRIALS, propose
from .passage_boundaries import inspect_boundaries
from .rebuild_policy import rebuild_evidence, trial_offers
from . import agent_trials, passage_tools, source_kit
from .trial_runtime import UnavailableLayout
from .tuning import COMPLETENESS_TRIAL, changed_config, comparison, make_plan, markdown, read_kit, select_winner


def _unpack(archive, root):
    with ZipFile(archive) as kit:
        seen = set()
        for member in kit.infolist():
            name = PurePosixPath(member.filename)
            if (not name.parts or name.parts[0] != "starter_kit" or ".." in name.parts
                    or "\\" in member.filename or name in seen or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError("Unexpected member in starter kit")
            seen.add(name)
            kit.extract(member, root)
    return root / "starter_kit"


def _runner(kit, temp, values):
    original_store = json.loads((kit / "agent_config.json").read_text())["vector_store"]
    executable = values.get("ANALYZER_RUNTIME_PYTHON")
    if executable:
        python = Path(executable).expanduser().absolute()
        if not python.is_file():
            raise ValueError("ANALYZER_RUNTIME_PYTHON must point to a Python with the kit's dependencies")
    else:
        uv = shutil.which("uv")
        if not uv:
            raise ValueError("Install uv or set ANALYZER_RUNTIME_PYTHON to the kit's Python")
        env_dir = temp / "runtime"
        result = subprocess.run([uv, "sync", "--python", "3.12", "--no-dev", "--no-install-project"],
                                cwd=kit, env=dict(os.environ, UV_PROJECT_ENVIRONMENT=str(env_dir)),
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode:
            raise ValueError("Could not install the starter kit dependencies. Check access to its package index "
                             "or set ANALYZER_RUNTIME_PYTHON to a provisioned environment.")
        python = env_dir / "bin/python"

    def run(rows, config, *, index_job=None):
        request, response = temp / "request.json", temp / "response.json"
        response.unlink(missing_ok=True)
        check_layout = config is not None and json.loads(config.read_text())["vector_store"] != original_store
        write_json(request, index_job or {"rows": rows, "config": str(config) if config else None, "check_layout": check_layout})
        # The OpenShell base installs its runtime in /sandbox/.local via PYTHONPATH.
        isolation = "-P" if values.get("ANALYZER_SANDBOX_RUNTIME") == "1" else "-I"
        result = subprocess.run([python, isolation, Path(__file__).with_name("trial_runtime.py"), request, response],
                                cwd=kit, env=values, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not response.is_file():
            raise ValueError(f"Starter kit runtime stopped before returning results (exit {result.returncode})")
        payload = json.loads(response.read_text())
        if result.returncode or "error" in payload:
            detail = payload.get("error", "runtime error")
            if index_job and index_job["operation"] == "build":
                raise UnavailableLayout(f"Index build failed ({payload.get('layout_reason') or detail})")
            if check_layout and detail == "UnavailableLayout":
                raise UnavailableLayout(payload["layout_reason"])
            if payload.get("http_status"):
                detail += f" HTTP {payload['http_status']}"
            raise ValueError(f"Starter kit evaluation failed ({detail}). Check its dependencies, "
                             "MaaS access and the original collection connection.")
        return payload
    return run


def _archive_rows(winner):
    return [dict(question_id=e.id, question=e.row.question, ground_truths=e.row.correct_answers,
                 ground_truths_context_ids=e.gold_document_keys, answer=e.row.answer,
                 contexts=[c.text for c in e.row.answer_contexts],
                 context_ids=[c.document_key for c in e.row.answer_contexts]) for e in winner.examples]


def _check_scorer(winner, measured):
    expected = {e.id: {m.name: m.score for m in e.row.metrics} for e in winner.examples}
    if (measured["means"] != {m.name: m.scores.mean for m in winner.pattern.evaluation.metrics}
            or {r["question_id"]: r["scores"] for r in measured["cases"]} != expected):
        raise ValueError("The runtime evaluator did not reproduce the exported scores. Check evaluator versions.")


def _publish(archive, destination, config, lock):
    with ZipFile(archive) as src, ZipFile(destination.with_suffix(".tmp"), "w") as dst:
        for member in src.infolist():
            data = src.read(member)
            if member.filename == "starter_kit/agent_config.json":
                data = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode()
            elif member.filename == "starter_kit/uv.lock" and lock.is_file():
                data = lock.read_bytes()
            dst.writestr(member, data)
    destination.with_suffix(".tmp").replace(destination)


def _source_gain(comparison_result, candidate):
    used = [c["delta"] for c, row in zip(comparison_result["cases"], candidate["cases"], strict=True)
            if row["source_passages_used"] > 0]
    comparison_result["questions_with_completed_passages"] = len(used)
    comparison_result["delta_on_those_questions"] = round(sum(used) / len(used), 4) if used else None
    return sum(used) > 0


def _eligible(name, result, candidate):
    if name == source_kit.TRIAL:
        return _source_gain(result, candidate)
    usage = result.get("passage_tool_usage")
    return not usage or usage["changed_retrievals"] > 0


def tune(artifacts, output_root, values, plan_only=False, runner_factory=_runner, decide=None, trial=None):
    if trial and decide:
        raise ValueError("Choose either a controlled trial or autonomous optimization")
    bundle = load_bundle(artifacts)
    facts, winner = select_winner(bundle)
    archive, config = read_kit(bundle, winner)
    actions = agent_trials.available(archive, bundle, winner, config)
    plan = make_plan(bundle, facts, winner, config, None if trial in agent_trials.TOOLS else trial)
    plan["agent_tools"] = actions
    if trial in agent_trials.TOOLS:
        if trial not in actions:
            raise ValueError(f"{trial} is unavailable for this starter kit or corpus")
        plan["changes"] = {trial: agent_trials.change(trial, actions[trial][0], "Controlled trial on the exported winner.")}
    source_index = None
    if plan_only or trial is None:
        plan["passage_boundaries"] = inspect_boundaries(bundle, winner, plan["evidence"])
    has_split = trial is None and bool(plan["passage_boundaries"]["matches"]) and source_kit.supported(archive)
    if trial == source_kit.TRIAL or has_split:
        source_index = source_kit.make_index(bundle)
        if trial == source_kit.TRIAL and (not source_index or not source_kit.supported(archive)):
            raise ValueError("Source-passages requires Docling continuations and the agentic starter kit retriever")
    if source_index:
        plan["source_index"] = {"documents": len(source_index), "continuations": sum(map(len, source_index.values()))}
        other = plan["changes"]
        plan["changes"] = {source_kit.TRIAL: source_kit.proposed_change()}
        if trial is None and other:
            next_arm = "prompt" if "prompt" in other else next(iter(other))
            plan["changes"][next_arm] = other[next_arm]
    if output_root.resolve().is_relative_to(bundle.root):
        raise ValueError("Choose an output directory outside the source artifacts")
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="tune-", dir=output_root.resolve()))
    report = {"plan": plan, "status": "Plan only. Live evaluation is pending.", "comparisons": {},
              "source_kit_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "trials": [],
              "optimizer": trial or ("maas" if decide else "fixed trials")}

    def save():
        write_json(output / "report.json", report)
        (output / "report.md").write_text(markdown(report))
        write_leaderboard(output, bundle, facts, winner, report)

    save()
    print(f"Report: {output / 'report.md'}", flush=True)
    if plan_only:
        return report
    if not plan["changes"] and not decide:
        shutil.copyfile(archive, output / "starter_kit.zip")
        report.update(status="Keep the original pattern. No applicable trial was identified.",
                      kit="starter_kit.zip", selected="original")
        save()
        return report

    step = "preparing the trial"
    try:
        held = None
        if values.get("ANALYZER_VALIDATION_BENCHMARK"):
            held = _holdout(Path(values["ANALYZER_VALIDATION_BENCHMARK"]).expanduser(), bundle)
            if not held:
                raise ValueError("The validation pool contains no questions outside the source run")
        # The run4-style kit reads connection settings from the environment. Newer
        # kits can obtain them from their named cluster secrets.
        if not config.get("secrets") and not values.get("MAAS_BASE_URL"):
            raise ValueError("Set MAAS_BASE_URL for this starter kit")
        if (config["vector_store"]["provider_type"] == "milvus" and not config.get("secrets")
                and not values.get("MILVUS_URI")):
            raise ValueError("Set MILVUS_URI for the winner's existing collection")
        with TemporaryDirectory(prefix="analyzer-tune-") as folder, ExitStack() as cleanup:
            temp = Path(folder).resolve()
            kit = _unpack(archive, temp)
            run = runner_factory(kit, temp, values)
            runners = {"original": run}
            archives = {"original": archive}
            locks = {"original": kit / "uv.lock"}
            if source_index:
                arm_folder = temp / "source-candidate"
                arm_folder.mkdir()
                source_archive = arm_folder / "source.zip"
                source_kit.build_kit(archive, source_archive, source_index)
                candidate_kit = _unpack(source_archive, arm_folder)
                runners[source_kit.TRIAL] = runner_factory(candidate_kit, arm_folder, values)
                archives[source_kit.TRIAL] = source_archive
                locks[source_kit.TRIAL] = candidate_kit / "uv.lock"
            archived = _archive_rows(winner)
            step = "checking the evaluator against the saved answers"
            _check_scorer(winner, run(archived, None))
            dev = [{k: r[k] for k in ("question_id", "question", "ground_truths", "ground_truths_context_ids")}
                   for r in archived]
            variants = {"original": config}
            objective = plan["objective"]

            def measure(split, name, rows):
                nonlocal step
                step = f"evaluating {name} on {split} questions"
                report["status"] = f"Evaluation in progress. Current step is {step}."
                save()
                path = temp / f"{name}.json"
                write_json(path, variants[name])
                result = runners.get(name, run)(rows, path)
                write_json(output / f"{split}-{name}.json", result)
                return result

            baseline = measure("development", "original", dev)
            report["fresh_baseline"] = baseline["means"]
            best = "original"
            best_score = baseline["means"][objective]
            retained = set()

            def discard_layout(job):
                if job["layout"]["collection_name"] not in retained:
                    run([], None, index_job=dict(job, operation="drop"))

            def trials():
                nonlocal step
                if not decide:
                    yield from plan["changes"].items()
                    return
                decisions = []
                if source_index:
                    change = plan["changes"][source_kit.TRIAL]
                    decisions.append(change)
                    yield source_kit.TRIAL, change
                for i in range(len(decisions), MAX_TRIALS):
                    step = f"choosing optimizer action {i + 1}"
                    offers, rule = trial_offers(plan, report["trials"], report["comparisons"])
                    decision_plan = dict(plan, agent_tools=offers, rebuild_rule=rule)
                    decision = decide(config, facts.allowed_parameters.get("number_of_chunks", []), decision_plan,
                                      baseline, report["comparisons"], decisions, values)
                    if (decision.get("action") == agent_trials.REBUILD
                            and decision.get("value") not in offers.get(agent_trials.REBUILD, [])):
                        report["stop_reason"] = "The proposed rebuild size was unavailable under the rebuild rule."
                        break
                    decisions.append(decision)
                    if decision.get("action") == "stop":
                        report["stop_reason"] = decision["reason"]
                        break
                    yield f"trial-{i + 1}", decision
                    if skipped := report["trials"][-1].get("skipped"):
                        decisions[-1] = dict(decision, skipped=skipped)
                else:
                    report["stop_reason"] = f"Reached the budget of {MAX_TRIALS} development trials."

            for name, change in trials():
                action = change.get("action")
                index_job = None
                if action in passage_tools.PROMPTS:
                    arm = temp / name
                    arm.mkdir()
                    archives[name] = arm / "reader.zip"
                    agent_trials.build_reader(archive, archives[name], action)
                    candidate_kit = _unpack(archives[name], arm)
                    runners[name] = runner_factory(candidate_kit, arm, values)
                    locks[name] = candidate_kit / "uv.lock"
                elif action == agent_trials.REBUILD:
                    layout = dict(method="recursive", chunk_size=change["value"],
                                  chunk_overlap=plan["parent_chunking"]["chunk_overlap"],
                                  collection_name=f"ai4rag_trial_{uuid4().hex}")
                    change = dict(change, new=layout)
                    index_job = dict(operation="build", parent=str(kit / "agent_config.json"), layout=layout,
                                     documents=[(k, str(p)) for k, p in source_kit.extraction_files(bundle)],
                                     receipt=str(temp / f"{name}-owner.json"))
                    cleanup.callback(discard_layout, index_job)
                variants[name] = changed_config(config, change)
                directory = output / "patterns" / name
                directory.mkdir(parents=True)
                write_json(directory / "agent_config.json", variants[name])
                report["trials"].append({"name": name, "parent": winner.pattern.name, "change": change})
                try:
                    if index_job:
                        step = f"building the Milvus collection for {name}"
                        report["status"] = step
                        save()
                        report["trials"][-1]["index_build"] = run([], None, index_job=index_job)
                    candidate = measure("development", name, dev)
                except UnavailableLayout as exc:
                    report["trials"][-1]["skipped"] = str(exc)
                    save()
                    continue
                cmp = comparison(baseline, candidate, objective)
                if action == agent_trials.REBUILD:
                    cmp["rebuild_evidence"] = rebuild_evidence(bundle, plan, baseline, candidate, change["value"])
                report["comparisons"][f"development-{name}"] = cmp
                qualifies = _eligible(name, cmp, candidate)
                if qualifies and candidate["means"][objective] > best_score:
                    best, best_score = name, candidate["means"][objective]
                save()
            if best != "original" and held:
                validation = [dict(question_id=str(i), question=r["question"], ground_truths=r["correct_answers"],
                                   ground_truths_context_ids=r["correct_answer_document_keys"]) for i, r in enumerate(held)]
                original = measure("validation", "original", validation)
                try:
                    candidate = measure("validation", best, validation)
                except UnavailableLayout as exc:
                    selected_trial = next(t for t in report["trials"] if t["name"] == best)
                    selected_trial["skipped"] = f"Validation: {exc}"
                    best = "original"
                else:
                    test = comparison(original, candidate, objective)
                    report["comparisons"][f"validation-{best}"] = test
                    qualifies = _eligible(best, test, candidate)
                    if not qualifies or test["delta"][objective] <= 0:
                        best = "original"
            if best == "original":
                report.update(status="Keep the original pattern. The trial did not establish a gain.",
                              kit="starter_kit.zip")
                shutil.copyfile(archive, output / report["kit"])
            else:
                status = "Improved on development and separate validation questions." if held else (
                    "Provisional gain on development questions. Fresh validation is pending.")
                name = "starter_kit.zip" if held else "provisional-starter_kit.zip"
                _publish(archives.get(best, archive), output / name, variants[best],
                         Path(values["ANALYZER_RUNTIME_LOCK"]) if values.get("ANALYZER_RUNTIME_LOCK")
                         else locks.get(best, kit / "uv.lock"))
                report.update(status=status, kit=name)
            report["selected"] = best
            save()
            if best != "original":
                retained.add(variants[best]["vector_store"]["collection_name"])
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        report["status"] = f"Stopped while {step}. {exc}"
        save()
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, help="Local run directory (ANALYZER_ARTIFACTS)")
    parser.add_argument("--output", type=Path, help="Parent directory for trial reports (ANALYZER_OUTPUT)")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--plan-only", action="store_true", help="Write the evidence and proposed changes offline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--autonomous", action="store_true",
                      help=f"Have the optimizer choose up to {MAX_TRIALS} trials using feedback from the evaluator")
    mode.add_argument("--trial", choices=[COMPLETENESS_TRIAL, source_kit.TRIAL, *agent_trials.TOOLS],
                      help="Evaluate only the named change to the winner")
    args = parser.parse_args(argv)
    try:
        if not args.env_file.exists() and args.env_file != Path(".env"):
            raise ValueError("The requested --env-file does not exist")
        values = {k: v for k, v in dotenv_values(args.env_file, interpolate=False).items() if v is not None}
        values.update(os.environ)
        artifacts = args.artifacts or values.get("ANALYZER_ARTIFACTS")
        output = args.output or values.get("ANALYZER_OUTPUT")
        if not artifacts or not output:
            raise ValueError("Set ANALYZER_ARTIFACTS and ANALYZER_OUTPUT or pass --artifacts and --output")
        report = tune(Path(artifacts).expanduser(), Path(output).expanduser(), values, args.plan_only,
                      decide=propose if args.autonomous else None, trial=args.trial)
        print(report["status"])
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0
