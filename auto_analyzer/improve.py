"""Build and replay a session-aware challenger to a completed agentic RAG run."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from pydantic import TypeAdapter

from . import session_index
from .trial_runtime import score
from .artifacts import load_bundle
from .diagnostics import compute_facts
from .schemas import BenchmarkRow


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def paired_report(baseline, challenger, routes):
    before, before_rows = score(baseline)
    after, after_rows = score(challenger)
    cases = []
    for old, new, route in zip(baseline, challenger, routes, strict=True):
        key = old["question_id"]
        if any(old[k] != new[k] for k in ("question_id", "question", "ground_truths", "ground_truths_context_ids")):
            raise ValueError("Paired evaluation requires matching questions and references")
        cases.append({
            "question": old["question"], "route": route,
            "reference_answers": old["ground_truths"], "reference_document_keys": old["ground_truths_context_ids"],
            "baseline_answer": old["answer"], "candidate_answer": new["answer"],
            "baseline_context_ids": old["context_ids"], "candidate_context_ids": new["context_ids"],
            "baseline_contexts": old["contexts"], "candidate_contexts": new["contexts"],
            "baseline": before_rows[key], "candidate": after_rows[key],
        })
    changes = [case["candidate"]["overall_score"] - case["baseline"]["overall_score"] for case in cases]
    return {"evaluator_versions": {pkg: version(pkg) for pkg in ("ai4rag", "unitxt")},
            "questions": len(cases), "baseline": before, "candidate": after,
            "wins": sum(d > 0 for d in changes), "ties": changes.count(0), "losses": sum(d < 0 for d in changes),
            "delta": {key: round(after[key] - mean, 4) for key, mean in before.items()},
            "cases": cases}


def _sources(bundle, folder):
    if bundle.discovered_documents_ref is None:
        raise ValueError("A discovered-documents descriptor is required to preserve source keys")
    files = {}
    names = set()
    for record in bundle.resolve(bundle.discovered_documents_ref)["documents"]:
        key = record["key"]
        name = Path(key).name
        if name in names or not name.lower().endswith(".md"):
            raise ValueError("This POC expects Markdown documents with distinct filenames")
        names.add(name)
        size = record.get("size_bytes")
        path = (folder / name).resolve()
        if (not path.is_relative_to(folder.resolve()) or not path.is_file()
                or (size is not None and path.stat().st_size != size)):
            raise ValueError(f"Missing or different source document: {name}")
        for extracted in bundle.root.glob("text-extraction/*/extracted_text"):
            docling = extracted / (key + ".json")
            if docling.is_file():
                exported, _ = bundle.read(docling)
                origin = exported.get("origin") or {}
                if origin.get("binary_hash") is not None:
                    digest = hashlib.sha256(path.read_bytes()).digest()
                    if int.from_bytes(digest[-8:], "big") != origin["binary_hash"]:
                        raise ValueError(f"Source content differs from the Docling export: {name}")
        files[key] = path
    return files


def _replay(bundle, candidate, db):
    before, after, routes = [], [], []
    if not candidate.examples or len(candidate.examples) != len(bundle.benchmark):
        raise ValueError("Replay needs the full exported benchmark")
    for example in candidate.examples:
        row = example.row
        if not example.gold_document_keys or not row.correct_answers:
            raise ValueError("Every evaluation row must match one benchmark row with references and source keys")
        base = dict(question_id=example.id, question=row.question, answer=row.answer,
                    contexts=[ctx.text for ctx in row.answer_contexts],
                    context_ids=[ctx.document_key for ctx in row.answer_contexts],
                    ground_truths=row.correct_answers, ground_truths_context_ids=example.gold_document_keys)
        hit = session_index.lookup(db, row.question)
        before.append(base)
        after.append(dict(base, answer=hit.answer, contexts=[hit.context], context_ids=[hit.document_key])
                     if hit else base)
        routes.append(hit.title if hit else "original_agent")
    report = paired_report(before, after, routes)
    for example, case in zip(candidate.examples, report["cases"], strict=True):
        recorded = {m.name: m.score for m in example.row.metrics}
        if any(recorded.get(k) != value for k, value in case["baseline"].items()):
            raise ValueError("Recomputed per-question baseline differs from the export. Check evaluator versions.")
    for metric in candidate.pattern.evaluation.metrics:
        if report["baseline"].get(metric.name) != metric.scores.mean:
            raise ValueError("Recomputed aggregate baseline differs from the export")
    return report


def _holdout(path, bundle):
    rows = TypeAdapter(list[BenchmarkRow]).validate_json(path.read_bytes())
    used = {question_key(row.question) for row in bundle.benchmark}
    unique = []
    for row in rows:
        key = question_key(row.question)
        if key not in used:
            if not row.correct_answers or not row.correct_answer_document_keys or (
                set(row.correct_answer_document_keys) - set(bundle.discovered_document_keys)
            ):
                raise ValueError("Holdout references must include answers and the original document keys")
            unique.append(row.model_dump())
            used.add(key)
    return unique


def question_key(question):
    return " ".join(re.findall(r"\w+", question.casefold()))


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unsupported starter kit layout for the single-turn Responses API")
    return source.replace(old, new)


def _write_kit(source, target, db, pattern):
    # Integrate at the single-turn serving boundary. Chat histories and explicit
    # system instructions still go through the kit's normal agent.
    with ZipFile(source) as original, ZipFile(target, "w") as output:
        prefix = "starter_kit/"
        for required in ("main.py", "Makefile", "pyproject.toml", "agent_config.json"):
            if original.namelist().count(prefix + required) != 1:
                raise ValueError(f"Expected one {required} in the starter kit")
        config = json.loads(original.read(prefix + "agent_config.json"))
        settings = pattern.settings
        if (config["template_id"] != "agentic_rag" or pattern.template_id != "agentic_rag"
                or config["vector_store"] != settings["store_binding"]
                or config["generation"]["model_id"] != settings["generation"]["model_id"]
                or any(config["retrieval"].get(k) != v for k, v in settings["retrieval"].items())
                or f"`{pattern.name}`" not in original.read(prefix + "README.md").decode().splitlines()[0]):
            raise ValueError("The starter kit must belong to the selected agentic pattern")
        if config["generation"].get("language_code") != "en":
            raise ValueError("The session abstract reader supports English patterns")
        for info in original.infolist():
            data = original.read(info)
            if info.filename == prefix + "main.py":
                source_text = _replace_once(data.decode(), "from agentic_rag.agent import create_rag",
                    "from pathlib import Path\nfrom agentic_rag import session_index\n"
                    "from agentic_rag.agent import create_rag")
                data = _replace_once(source_text, "result = await _invoke_with_retry(messages)",
                    'hit = None\n        if len(messages) == 1 and messages[0]["role"] == "user":\n'
                    '            db = Path(session_index.__file__).with_name("sessions.sqlite")\n'
                    '            hit = await asyncio.to_thread(session_index.lookup, db, messages[0]["content"])\n'
                    '        result = ({"content": hit.answer, "context": [hit.context]} if hit\n'
                    '                  else await _invoke_with_retry(messages))').encode()
            elif info.filename == prefix + "pyproject.toml":
                data += b'\n[tool.setuptools.package-data]\nagentic_rag = ["sessions.sqlite"]\n'
            elif info.filename == prefix + "Makefile":
                # This kit hardcodes the OpenShift Route as well as the image name.
                data = (data.replace(b"agent-client", b"agent-sessions-client")
                        .replace(b"openshell-rag-agent", b"openshell-rag-sessions")
                        .replace(b"openshell-agentic-rag", b"openshell-agentic-rag-sessions")
                        .replace(b"OPENSHELL_SANDBOX_NAME", b"OPENSHELL_SESSIONS_SANDBOX_NAME")
                        .replace(b":-rag-sandbox", b":-rag-sessions"))
            output.writestr(info, data)
        for path, name in [(Path(session_index.__file__), "session_index.py"), (db, "sessions.sqlite")]:
            output.write(path, prefix + "src/agentic_rag/" + name, compress_type=ZIP_DEFLATED)
    return config


def improve(artifacts, documents, output, benchmark=None):
    output = output.resolve()
    bundle = load_bundle(artifacts)
    facts = compute_facts(bundle)
    winner = next((c for c in facts.candidates if c.objective_score is not None), None)
    if winner is None or (facts.objective_evaluator, facts.objective) != ("custom", "overall_score"):
        raise ValueError("Replay needs a ranked winner on custom/overall_score")
    candidate = next(c for c in bundle.candidates if c.pattern.name == winner.name)
    if {(m.evaluator, m.name) for m in candidate.pattern.evaluation.metrics} != {
        ("unitxt", "answer_correctness"), ("unitxt", "faithfulness"),
        ("unitxt", "context_correctness"), ("custom", "overall_score"),
    }:
        raise ValueError("This POC supports the three Unitxt metrics and their overall_score")
    files = _sources(bundle, documents)
    kits = list(bundle.root.glob("rag-templates-optimization/*/starter_kit/starter_kit.zip"))
    if len(kits) != 1:
        raise ValueError("Expected one exported starter kit")
    if any(output.is_relative_to(p.resolve()) for p in (artifacts, documents)):
        raise ValueError("Output must be outside the run and source documents")
    if output.exists():
        raise ValueError("Choose a new output directory for this experiment")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "candidate"
        work.mkdir()
        db = work / "sessions.sqlite"
        count = session_index.build_index(db, files)
        report = _replay(bundle, candidate, db)
        config = _write_kit(kits[0], work / "starter_kit.zip", db, candidate.pattern)
        write_json(work / "baseline-agent_config.json", config)
        report.update(mode="development_replay", run_id=bundle.run_id, pattern=winner.name,
                      indexed_abstracts=count, documents_sha256={
                          k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()},
                      starter_kit_sha256=hashlib.sha256(kits[0].read_bytes()).hexdigest())
        if benchmark:
            held = _holdout(benchmark, bundle)
            write_json(work / "holdout.json", held)
            report["unused_questions"] = len(held)
        # A separate cluster experiment can change only the native Milvus index.
        raw = bundle.resolve(candidate.pattern_ref)
        spec = raw.get("indexing", {}).get("pipeline_spec", {})
        params = spec.get("parameters", {})
        if (config["vector_store"]["provider_type"] == "milvus" and
                spec.get("pipeline_name") == "documents-indexing-pipeline" and
                params.get("chunking_method") == "recursive"):
            collection = "analyzer_hybrid_" + uuid4().hex
            write_json(work / "indexing-parameters.json", dict(params, collection_name=collection,
                       chunking_method="hybrid", chunk_overlap=0))
            write_json(work / "native-agent_config.json", dict(config, vector_store=dict(
                config["vector_store"], collection_name=collection)))
        write_json(work / "replay.json", report)
        work.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--documents", required=True, type=Path, help="Directory of original Summit Markdown files")
    parser.add_argument("--benchmark", type=Path, help="Optional benchmark pool to filter for fresh evaluation")
    parser.add_argument("--output", required=True, type=Path, help="New experiment output directory")
    args = parser.parse_args(argv)
    try:
        report = improve(args.artifacts, args.documents, args.output.resolve(), args.benchmark)
    except ImportError as exc:
        print(f"Run improve with the AI4RAG evaluator environment ({exc}).", file=sys.stderr)
        return 1
    except (ValueError, OSError, sqlite3.Error, KeyError, BadZipFile) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"{report['pattern']} on {report['questions']} development questions: "
          f"{report['baseline']['overall_score']:.4f} -> {report['candidate']['overall_score']:.4f}")
    print(f"Paired answers and scores: {args.output / 'replay.json'}")
    return 0
