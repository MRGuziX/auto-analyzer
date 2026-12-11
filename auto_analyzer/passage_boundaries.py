"""Locate cut-off passages in the local winner's saved contexts and Docling export."""

from collections import defaultdict
from pathlib import PurePosixPath
import re

from .artifacts import Bundle


def _node(document, ref):
    if ref == "#/body":
        return document.get("body")
    match = re.fullmatch(r"#/(texts|groups)/(\d+)", ref) if isinstance(ref, str) else None
    if match:
        nodes = document.get(match[1])
        if isinstance(nodes, list) and int(match[2]) < len(nodes):
            return nodes[int(match[2])]
    return None


def _next_block(document, block):
    parent_ref = block.get("parent")
    if not isinstance(parent_ref, dict):
        return None
    parent = _node(document, parent_ref.get("$ref"))
    if not isinstance(parent, dict) or not isinstance(parent.get("children"), list):
        return None
    # Reading order comes from the parent's children. Consecutive texts[] offsets
    # can have a heading, table, or group between them in the actual document.
    children = parent["children"]
    anchor = {"$ref": block.get("self_ref")}
    if anchor not in children:
        return None
    index = children.index(anchor) + 1
    if index < len(children) and isinstance(children[index], dict):
        ref = children[index].get("$ref")
        after = _node(document, ref)
        if (isinstance(after, dict) and after.get("label") in {"text", "paragraph", "list_item", "code"}
                and after.get("self_ref") == ref and after.get("parent") == parent_ref
                and isinstance(after.get("text"), str) and after["text"].strip()):
            return after
    return None


def inspect_boundaries(bundle, winner, evidence):
    weak = {case["question"] for case in evidence}
    by_document = defaultdict(list)
    for example in winner.examples:
        if example.row.question not in weak:
            continue
        for rank, passage in enumerate(example.row.answer_contexts, 1):
            if passage.text.rstrip().endswith((":", "：")):
                anchor = re.split(r"\n\s*\n", passage.text.strip())[-1]
                by_document[passage.document_key].append((example, rank, " ".join(anchor.split())))

    roots = sorted(bundle.root.glob("text-extraction/*/extracted_text"))
    report = {"eligible_passages": sum(map(len, by_document.values())), "checked_documents": 0,
              "unavailable_documents": [], "matches": []}
    for key, passages in by_document.items():
        relative = PurePosixPath(key + ".json")
        # Parse one optional extraction at a time without retaining it in the scoring bundle.
        source = Bundle(bundle.root)
        try:
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Expected a document key relative to the extraction")
            paths = [root / relative for root in roots if (root / relative).is_file()]
            if len(paths) != 1 or not paths[0].resolve().is_relative_to(bundle.root):
                raise ValueError("Expected one source inside the export")
            if paths[0].stat().st_size > 32 * 1024 * 1024:
                raise ValueError("Extraction exceeds offline inspection budget")
            document, ref = source.read(paths[0])
            if (not isinstance(document, dict) or document.get("schema_name") != "DoclingDocument"
                    or not isinstance(document.get("texts"), list)):
                raise ValueError("Expected Docling texts")
        except (OSError, ValueError):
            report["unavailable_documents"].append(key)
            continue
        report["checked_documents"] += 1
        anchors = {anchor: [] for _, _, anchor in passages}
        for block in document["texts"]:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                text = " ".join(block["text"].split())
                if text in anchors:
                    anchors[text].append(block)
        artifact = source.artifacts[ref.artifact_id]
        for example, rank, anchor in passages:
            blocks = anchors[anchor]
            if len(blocks) != 1 or blocks[0].get("label") not in {"text", "paragraph", "list_item"}:
                continue
            following = _next_block(document, blocks[0])
            if not following:
                continue
            continuation = " ".join(following["text"].split())
            if any(continuation in " ".join(c.text.split()) for c in example.row.answer_contexts):
                continue
            report["matches"].append({
                "question": example.row.question, "passage_rank": rank, "document_key": key,
                "source": artifact.path, "sha256": artifact.sha256, "anchor_ref": blocks[0]["self_ref"],
                "next_ref": following["self_ref"], "next_label": following["label"], "preview": continuation[:240],
            })
    report["matches"].sort(key=lambda m: (m["question"], m["passage_rank"]))
    return report
