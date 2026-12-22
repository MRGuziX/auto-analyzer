"""Discover and package executable trials for supported AutoRAG exports."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import passage_tools, section_headers, source_kit
from .evidence import trace_rows

REBUILD = "rebuild-chunks"
COMPRESSION = "context-compression-control"
HEADER = "metadata-header"
STACK = "stack-winners"
TOOLS = (*passage_tools.PROMPTS, REBUILD, COMPRESSION, HEADER)
ADAPTER_TOOLS = (*passage_tools.PROMPTS, HEADER)


def rebuild_overlap(parent, size):
    """Retain a parent fraction within the supported 15–20 percent overlap band."""
    ratio = parent["chunk_overlap"] / parent["chunk_size"]
    return min(size - 1, round(size * min(.20, max(.15, ratio))))


CALL = b"retriever=initialize_retriever("
AGENT = source_kit.PACKAGE + "agent.py"
ADAPTER = source_kit.PACKAGE + "passage_tools.py"


def available(archive, bundle, winner, config):
    actions = {}
    with ZipFile(archive) as kit:
        agent = kit.read(AGENT) if AGENT in kit.namelist() else b""
        if (agent.count(CALL) == 1 and agent.splitlines().count(source_kit.IMPORT) == 1
                and b"foundation_model=foundation_model" in agent and ADAPTER not in kit.namelist()):
            actions[HEADER] = [True]
            actions[passage_tools.EVIDENCE] = [True]
            if config["retrieval"]["number_of_chunks"] < 100:
                actions[passage_tools.RERANK] = [True]
        if (b"config.enable_context_compression" in agent and config.get("template_id", "").startswith("agentic")
                and config.get("agentic", {}).get("enable_context_compression") is True):
            traces = trace_rows(bundle, winner)
            if any(traces.get((e.row.conversation_id, e.row.question), {}).get("context_compression_fallback") is True
                   for e in winner.examples if e.benchmark_ref is not None):
                actions[COMPRESSION] = [False]
    chunks = winner.pattern.settings.get("chunking", {})
    embedding = config["embedding"]
    if (config["vector_store"]["provider_type"] == "milvus" and chunks.get("method") == "recursive"
            and not chunks.get("include_metadata") and embedding.get("binding", {}).get("type", "maas") == "maas"
            and type(chunks.get("chunk_size")) is int and type(chunks.get("chunk_overlap")) is int
            and 0 <= chunks["chunk_overlap"] < chunks["chunk_size"] and bundle.discovered_document_keys
            and {k for k, _ in source_kit.extraction_files(bundle)} == set(bundle.discovered_document_keys)):
        sizes = [n for n in (128, 256, 512, 1024) if n != chunks.get("chunk_size")]
        if sizes:
            actions[REBUILD] = sorted(sizes, key=lambda n: abs(n - chunks["chunk_size"]))
    return actions


def change(action, value, why):
    if action == COMPRESSION:
        return {"action": action, "field": "agentic.enable_context_compression", "old": True, "new": False, "why": why}
    if action == HEADER:
        return {"action": action, "field": "retrieval.metadata_header", "old": False, "new": True, "why": why}
    if action == REBUILD:
        return {"action": action, "field": "vector_store.rebuilt_layout", "value": value,
                "old": None, "new": value, "why": why}
    return {"action": action, "field": "retrieval.passage_tool", "old": None, "new": action, "why": why}


def build_reader(archive, destination, mode, header_index=None):
    if mode not in ADAPTER_TOOLS:
        raise ValueError("Unknown passage tool")
    with ZipFile(archive) as src, ZipFile(destination, "w") as dst:
        for member in src.infolist():
            data = src.read(member)
            if member.filename == AGENT:
                data = data.replace(source_kit.IMPORT, b"from .passage_tools import initialize_trial_retriever")
                data = data.replace(CALL, f"retriever=initialize_trial_retriever(foundation_model, {mode!r}, ".encode())
            dst.writestr(member, data)
        dst.write(Path(passage_tools.__file__), ADAPTER)
        if mode == HEADER:
            dst.write(Path(section_headers.__file__), source_kit.PACKAGE + "section_headers.py")
            dst.writestr(source_kit.PACKAGE + "section_header_index.py", "INDEX = " + repr(header_index or {}) + "\n",
                         compress_type=ZIP_DEFLATED)
