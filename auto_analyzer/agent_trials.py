"""Discover and package executable trials for supported AutoRAG exports."""

from pathlib import Path
from zipfile import ZipFile

from . import passage_tools, source_kit

REBUILD = "rebuild-chunks"
TOOLS = (*passage_tools.PROMPTS, REBUILD)
CALL = b"retriever=initialize_retriever("
AGENT = source_kit.PACKAGE + "agent.py"
ADAPTER = source_kit.PACKAGE + "passage_tools.py"


def available(archive, bundle, winner, config):
    actions = {}
    with ZipFile(archive) as kit:
        agent = kit.read(AGENT) if AGENT in kit.namelist() else b""
        if (agent.count(CALL) == 1 and agent.splitlines().count(source_kit.IMPORT) == 1
                and b"foundation_model=foundation_model" in agent and ADAPTER not in kit.namelist()):
            actions[passage_tools.EVIDENCE] = [True]
            if config["retrieval"]["number_of_chunks"] < 100:
                actions[passage_tools.RERANK] = [True]
    chunks = winner.pattern.settings.get("chunking", {})
    embedding = config["embedding"]
    if (config["vector_store"]["provider_type"] == "milvus" and chunks.get("method") == "recursive"
            and not chunks.get("include_metadata") and embedding.get("binding", {}).get("type", "maas") == "maas"
            and type(chunks.get("chunk_size")) is int and type(chunks.get("chunk_overlap")) is int
            and 0 <= chunks["chunk_overlap"] < chunks["chunk_size"] and bundle.discovered_document_keys
            and {k for k, _ in source_kit.extraction_files(bundle)} == set(bundle.discovered_document_keys)):
        sizes = [n for n in (128, 256, 512, 1024) if n > chunks["chunk_overlap"] and n != chunks.get("chunk_size")]
        if sizes:
            actions[REBUILD] = sorted(sizes, key=lambda n: abs(n - chunks["chunk_size"]))
    return actions


def change(action, value, why):
    if action == REBUILD:
        return {"action": action, "field": "vector_store.rebuilt_layout", "value": value,
                "old": None, "new": value, "why": why}
    return {"action": action, "field": "retrieval.passage_tool", "old": None, "new": action, "why": why}


def build_reader(archive, destination, mode):
    if mode not in passage_tools.PROMPTS:
        raise ValueError("Unknown passage tool")
    with ZipFile(archive) as src, ZipFile(destination, "w") as dst:
        for member in src.infolist():
            data = src.read(member)
            if member.filename == AGENT:
                data = data.replace(source_kit.IMPORT, b"from .passage_tools import initialize_trial_retriever")
                data = data.replace(CALL, f"retriever=initialize_trial_retriever(foundation_model, {mode!r}, ".encode())
            dst.writestr(member, data)
        dst.write(Path(passage_tools.__file__), ADAPTER)
