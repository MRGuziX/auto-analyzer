"""Bridge the producer's KFP artifacts to the existing OpenShell worker."""

from io import BytesIO
import json
from pathlib import PurePosixPath
import shutil
import tarfile
from zipfile import ZipFile


def pack_inputs(destination, *, patterns, kit, benchmark, documents, extraction, search, stage_map, statuses=(),
                composite_promotion=False):
    """Stage only the inputs consumed by the analyzer, retaining the producer's directory layout."""
    descriptor = documents / "documents_descriptor.json"
    optimization = "run/rag-templates-optimization/input/"
    discovery = "run/documents-discovery/input/"
    with tarfile.open(destination, "w:gz", dereference=True) as archive:
        def add(path, member, root):
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Expected a regular artifact file for {member}")
            archive.add(path, arcname=member, recursive=False)

        add(kit, optimization + "starter_kit/starter_kit.zip", kit.parent)
        add(benchmark, discovery + "test_data", benchmark.parent)
        add(descriptor, discovery + "discovered_documents/documents_descriptor.json", documents)
        add(search, "run/search-space-preparation/input/search_space_report", search.parent)
        add(stage_map / "component_stage_map.json",
            "run/publish-component-stage-map/input/component_stage_map/component_stage_map.json", stage_map)
        # Older compiled KFP components can only publish a single section.field.
        manifest = json.dumps({"composite_promotion": composite_promotion}).encode()
        member = tarfile.TarInfo("run/analyzer_publisher.json")
        member.size = len(manifest)
        archive.addfile(member, BytesIO(manifest))
        seen_status = set()
        for path in statuses:
            file = path / "component_status.json" if path.is_dir() else path
            component = json.loads(file.read_text())["component_id"]
            if not isinstance(component, str) or not component.replace("_", "").replace("-", "").isalnum():
                raise ValueError("Invalid upstream component ID")
            if component not in seen_status:
                add(file, f"run/{component}/input/component_status/component_status.json", file.parent)
                seen_status.add(component)
        for path in sorted(patterns.iterdir()):
            if path.is_dir():
                for name in ("pattern.json", "evaluation_results.json", "conversations.json"):
                    if (path / name).is_file():
                        add(path / name, optimization + f"rag_patterns/{path.name}/{name}", patterns)
        for key in sorted({row["key"] for row in json.loads(descriptor.read_text())["documents"]}):
            relative = PurePosixPath(key + ".json")
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Expected a relative document key")
            path = extraction / relative
            if path.is_file() and path.stat().st_size <= 32 * 1024 * 1024:
                add(path, "run/text-extraction/input/extracted_text/" + relative.as_posix(), extraction)


def publish_results(results, parent_kit, kit_output, leaderboard_output):
    """Keep provisional candidates in the full report and expose a deployable ZIP separately."""
    with ZipFile(results) as archive:
        reports = [p for p in archive.namelist() if p.endswith("/report.json")]
        if len(reports) != 1:
            raise ValueError("Expected one optimizer report")
        report = json.loads(archive.read(reports[0]))
        folder = reports[0].rsplit("/", 1)[0]
        kit = report["kit"]
        if kit not in {"starter_kit.zip", "provisional-starter_kit.zip"}:
            raise ValueError("Unknown optimizer kit decision")
        outputs = [(leaderboard_output, "leaderboard.html")]
        selected = report["plan"]["pattern"]
        kit_output.parent.mkdir(parents=True, exist_ok=True)
        if kit == "provisional-starter_kit.zip":
            shutil.copyfile(parent_kit, kit_output)
        else:
            outputs.append((kit_output, kit))
            if report["selected"] != "original":
                selected = report["selected"]
        for destination, member in outputs:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(f"{folder}/{member}") as source, destination.open("wb") as out:
                shutil.copyfileobj(source, out)
    return selected
