"""Read local exports as data, without importing or contacting their producers."""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from .schemas import Artifact, BenchmarkRow, EvaluationRow, EvidenceRef, Example, Pattern


class ArtifactError(ValueError):
    pass


@dataclass
class Candidate:
    pattern: Pattern
    pattern_ref: EvidenceRef
    examples: list[Example]


@dataclass
class Bundle:
    root: Path
    artifacts: dict[str, Artifact] = field(default_factory=dict)
    documents: dict[str, Any] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)
    statuses: list[tuple[EvidenceRef, dict]] = field(default_factory=list)
    search_space: dict = field(default_factory=dict)
    search_ref: EvidenceRef | None = None
    benchmark: list[BenchmarkRow] = field(default_factory=list)
    benchmark_ref: EvidenceRef | None = None
    discovered_document_keys: list[str] = field(default_factory=list)
    discovered_documents_ref: EvidenceRef | None = None
    run_id: str | None = None
    limitations: list[str] = field(default_factory=list)

    def read(self, path: Path) -> tuple[Any, EvidenceRef]:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise ArtifactError("Artifact path leaves the supplied run directory")
        relative = resolved.relative_to(self.root).as_posix()
        try:
            raw = resolved.read_bytes()
            data = json.loads(raw, parse_constant=_reject_constant, parse_float=_finite_float)
        except (OSError, ValueError, UnicodeError) as exc:
            raise ArtifactError(f"Cannot read valid JSON: {relative}") from exc
        digest = hashlib.sha256(raw).hexdigest()
        artifact_id = hashlib.sha256((relative + digest).encode()).hexdigest()[:20]
        self.artifacts[artifact_id] = Artifact(id=artifact_id, path=relative, sha256=digest)
        self.documents[artifact_id] = data
        return data, EvidenceRef(artifact_id=artifact_id, pointer="")

    def resolve(self, ref: EvidenceRef) -> Any:
        value = self.documents[ref.artifact_id]
        if ref.pointer:
            if not ref.pointer.startswith("/"):
                raise ValueError("Invalid JSON pointer")
            for part in ref.pointer[1:].split("/"):
                key = part.replace("~1", "/").replace("~0", "~")
                if isinstance(value, list):
                    if not key.isdecimal() or str(int(key)) != key:
                        raise ValueError("Invalid JSON array offset")
                    value = value[int(key)]
                else:
                    value = value[key]
        return value


def _reject_constant(value: str):
    raise ValueError(f"Non-finite JSON constant {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number exceeds finite floating-point range")
    return number


def child_ref(ref: EvidenceRef, suffix: str) -> EvidenceRef:
    return EvidenceRef(artifact_id=ref.artifact_id, pointer=ref.pointer + suffix)


def example_key(row: EvaluationRow | BenchmarkRow) -> tuple:
    return row.question, tuple(row.correct_answers)


def _one_optional(bundle: Bundle, pattern: str, label: str):
    paths = sorted(bundle.root.glob(pattern))
    if not paths:
        bundle.limitations.append(f"{label} is unavailable.")
        return None, None
    if len(paths) != 1:
        bundle.limitations.append(f"Multiple {label} artifacts found; this optional input was not used.")
        return None, None
    return bundle.read(paths[0])


def load_bundle(root: Path) -> Bundle:
    root = root.resolve()
    if not root.is_dir():
        raise ArtifactError("--artifacts must name an existing run directory")
    bundle = Bundle(root)
    directories = sorted(root.glob("rag-templates-optimization/*/rag_patterns"))
    if len(directories) > 1:
        raise ArtifactError("Multiple optimization exports found; supply one run directory")
    pattern_dirs = sorted(p for p in directories[0].iterdir() if p.is_dir()) if directories else []
    try:
        for directory in pattern_dirs:
            pattern_file = directory / "pattern.json"
            rows_file = directory / "evaluation_results.json"
            if not pattern_file.is_file() or not rows_file.is_file():
                bundle.limitations.append(f"Incomplete candidate directory {directory.name}; candidate omitted.")
                continue
            raw_pattern, pattern_ref = bundle.read(pattern_file)
            pattern = Pattern.model_validate(raw_pattern)
            raw_rows, rows_ref = bundle.read(rows_file)
            rows = TypeAdapter(list[EvaluationRow]).validate_python(raw_rows)
            if len({(m.name, m.evaluator) for m in pattern.evaluation.metrics}) != len(pattern.evaluation.metrics):
                raise ArtifactError(f"Duplicate aggregate metric in {directory.name}")
            examples = []
            for index, row in enumerate(rows):
                if len({(m.name, m.evaluator) for m in row.metrics}) != len(row.metrics):
                    raise ArtifactError(f"Duplicate per-example metric in {directory.name}, row {index}")
                examples.append(Example(
                    id=f"example:{rows_ref.artifact_id}:{index}", candidate=pattern.name,
                    record_index=index, row=row, evidence_ref=child_ref(rows_ref, f"/{index}"),
                ))
            bundle.candidates.append(Candidate(pattern, pattern_ref, examples))
        names = [candidate.pattern.name for candidate in bundle.candidates]
        if len(names) != len(set(names)):
            raise ArtifactError("Candidate names must be unique within a run")

        for path in sorted(root.glob("*/*/component_status/component_status.json")):
            status, ref = bundle.read(path)
            if not isinstance(status, dict) or not isinstance(status.get("stages"), list):
                raise ArtifactError("Component status must contain a stages list")
            if not isinstance(status.get("component_id"), str):
                raise ArtifactError("Component status must name its component")
            for stage in status["stages"]:
                if (not isinstance(stage, dict) or not isinstance(stage.get("id"), str)
                        or not isinstance(stage.get("status"), dict)
                        or not isinstance(stage["status"].get("state"), str)):
                    raise ArtifactError("Every component stage must have an ID and recorded state")
                if "metrics" in stage and not isinstance(stage["metrics"], dict):
                    raise ArtifactError("Stage metrics must be a JSON object when present")
            bundle.statuses.append((ref, status))

        benchmark, benchmark_ref = _one_optional(bundle, "documents-discovery/*/test_data", "benchmark")
        if benchmark is not None:
            rows = TypeAdapter(list[BenchmarkRow]).validate_python(benchmark)
            bundle.benchmark = rows
            bundle.benchmark_ref = benchmark_ref
            counts = Counter(example_key(row) for row in rows)
            gold = {example_key(row): (index, row) for index, row in enumerate(rows)}
            for candidate in bundle.candidates:
                seen = Counter(example_key(example.row) for example in candidate.examples)
                ambiguous = 0
                for example in candidate.examples:
                    key = example_key(example.row)
                    if counts[key] != 1 or seen[key] != 1:
                        ambiguous += 1
                        continue
                    index, row = gold[key]
                    example.gold_document_keys = row.correct_answer_document_keys
                    example.benchmark_ref = child_ref(benchmark_ref, f"/{index}")
                if ambiguous:
                    bundle.limitations.append(
                        f"{candidate.pattern.name}: {ambiguous} examples have missing/ambiguous benchmark matches."
                    )

        discovered, discovered_ref = _one_optional(
            bundle, "documents-discovery/*/discovered_documents/documents_descriptor.json", "discovered documents"
        )
        if discovered is not None:
            if not isinstance(discovered, dict) or not isinstance(discovered.get("documents"), list):
                raise ArtifactError("Discovered-documents descriptor must contain a documents list")
            keys = []
            for document in discovered["documents"]:
                if not isinstance(document, dict) or not isinstance(document.get("key"), str):
                    raise ArtifactError("Every discovered document must have a string key")
                keys.append(document["key"])
            bundle.discovered_document_keys = keys
            bundle.discovered_documents_ref = discovered_ref

        search, ref = _one_optional(bundle, "search-space-preparation/*/search_space_report", "search space")
        if search is not None:
            if not isinstance(search, dict):
                raise ArtifactError("Search-space report must be a JSON object")
            bundle.search_space, bundle.search_ref = search, ref
        stage_map, _ = _one_optional(
            bundle, "publish-component-stage-map/*/component_stage_map/component_stage_map.json", "stage map"
        )
        if stage_map is not None:
            if not isinstance(stage_map, dict):
                raise ArtifactError("Stage map must be a JSON object")
            run_id = stage_map.get("kfp_run_id")
            bundle.run_id = run_id if isinstance(run_id, str) else None
    except ValidationError as exc:
        raise ArtifactError("Artifact fields do not match the supported AutoRAG export schema") from exc

    if not bundle.candidates and not bundle.statuses:
        raise ArtifactError("No complete candidate exports or component statuses found in this run")
    if not bundle.candidates:
        bundle.limitations.append("No complete candidates: report is limited to recorded execution evidence.")
    if not bundle.statuses:
        bundle.limitations.append("No component status artifacts; execution status is unknown.")
    return bundle
