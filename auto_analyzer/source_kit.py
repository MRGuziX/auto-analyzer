"""Build a companion passage index from the export and install it in a kit."""

from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from . import source_retriever
from .artifacts import ArtifactError, Bundle
from .passage_boundaries import _next_block, _node

TRIAL = "source-passages"
PACKAGE = "starter_kit/src/agentic_rag/"
IMPORT = b"from .tools import initialize_retriever"


def proposed_change():
    return {"action": TRIAL, "field": "retrieval.complete_source_passages", "old": False, "new": True,
            "why": "Recover a cut-off passage from its source section when it matches the query. "
                   "Keep the original retrieval's text byte budget."}


def extraction_files(bundle):
    roots = sorted(bundle.root.glob("text-extraction/*/extracted_text"))
    for key in bundle.discovered_document_keys:
        relative = PurePosixPath(key + ".json")
        if relative.is_absolute() or ".." in relative.parts:
            continue
        paths = [folder / relative for folder in roots if (folder / relative).is_file()]
        if (len(paths) == 1 and paths[0].resolve().is_relative_to(bundle.root)
                and paths[0].stat().st_size <= 32 * 1024 * 1024):
            yield key, paths[0]


def _continuations(document):
    """Index direct body siblings in Docling reading order under their real heading path."""
    anchors = {}
    counts = Counter(" ".join(block["text"].split()) for block in document.get("texts", [])
                     if isinstance(block, dict) and isinstance(block.get("text"), str))
    headings = {}
    for child in document["body"]["children"]:
        node = _node(document, child.get("$ref")) if isinstance(child, dict) else None
        if not isinstance(node, dict):
            continue
        text = node.get("text")
        if not isinstance(text, str):
            continue
        text = text.strip()
        if node.get("label") in {"title", "section_header"}:
            level = node.get("level", 0)
            if type(level) is not int:
                continue
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = text
        elif text.endswith((":", "：")) and node.get("label") in {"paragraph", "text", "list_item"}:
            anchor = " ".join(text.split())
            after = _next_block(document, node)
            if counts[anchor] == 1 and after:
                section = [v for k, v in headings.items() if k > 0] or list(headings.values())
                anchors[anchor] = [" / ".join(section), after["text"].strip()]
    return anchors


def make_index(bundle):
    index = {}
    for key, path in extraction_files(bundle):
        # Release the source tree after each document. Only continuations go in the kit.
        try:
            document, _ = Bundle(bundle.root).read(path)
        except ArtifactError:
            continue
        if (isinstance(document, dict) and document.get("schema_name") == "DoclingDocument"
                and isinstance(document.get("texts"), list) and isinstance(document.get("body"), dict)
                and isinstance(document["body"].get("children"), list)):
            continuations = _continuations(document)
            if continuations:
                index[key] = continuations
    return index


def supported(archive):
    with ZipFile(archive) as kit:
        return (PACKAGE + "agent.py" in kit.namelist() and
                kit.read(PACKAGE + "agent.py").splitlines().count(IMPORT) == 1 and
                not any(PACKAGE + name in kit.namelist() for name in ("source_retriever.py", "source_passage_index.py")))


def build_kit(archive, destination, index):
    if not supported(archive) or not index:
        raise ValueError("Source-passages requires a supported starter kit and at least one source continuation")
    with ZipFile(archive) as source, ZipFile(destination, "w", compression=ZIP_DEFLATED) as dest:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == PACKAGE + "agent.py":
                data = b"".join(line.replace(IMPORT, b"from .source_retriever import initialize_retriever")
                                if line.rstrip(b"\r\n") == IMPORT else line for line in data.splitlines(keepends=True))
            dest.writestr(info, data)
        dest.write(Path(source_retriever.__file__), PACKAGE + "source_retriever.py")
        # A generated data module is included by the kit's existing Python-package discovery.
        dest.writestr(PACKAGE + "source_passage_index.py", "INDEX = " + repr(index) + "\n")
