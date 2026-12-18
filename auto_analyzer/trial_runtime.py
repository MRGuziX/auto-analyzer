"""Run with the exported kit runtime so inference and scoring use its dependencies."""

import base64
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter


class MissingMilvusCollection(ValueError):
    """The winner's original index must exist before constructing its retriever."""


class UnavailableLayout(ValueError):
    """A borrowed collection is absent, empty or incompatible with the winner."""


def _check_layout(client, name, config):
    from pymilvus import DataType
    from pymilvus.client.types import LoadState

    if client.get_load_state(name, timeout=20)["state"] != LoadState.Loaded:
        raise UnavailableLayout("The borrowed collection is not loaded for search")
    fields = {field["name"]: field for field in client.describe_collection(name, timeout=20)["fields"]}
    types = {"vector": DataType.FLOAT_VECTOR, "content": DataType.VARCHAR, "metadata": DataType.JSON,
             "chunk_id": DataType.VARCHAR}
    if config["retrieval"].get("search_mode") == "hybrid":
        types["sparse"] = DataType.SPARSE_FLOAT_VECTOR
    if any(fields.get(key, {}).get("type") != dtype for key, dtype in types.items()):
        raise UnavailableLayout("The collection lacks fields required by the exported retriever")
    if str(fields["vector"].get("params", {}).get("dim")) != str(config["embedding"]["dimension"]):
        raise UnavailableLayout("The collection has a different embedding dimension")
    if int(client.get_collection_stats(name, timeout=20)["row_count"]) == 0:
        raise UnavailableLayout("The collection contains no passages")


@contextmanager
def _milvus_client():
    from pymilvus import MilvusClient

    if not os.environ.get("MILVUS_URI"):
        from agentic_rag.config import AgentConfig
        from agentic_rag.secret_loader import load_credentials

        load_credentials(AgentConfig.from_env())
    uri = os.environ["MILVUS_URI"]
    options = {"uri": uri, "token": os.environ.get("MILVUS_TOKEN", ""), "timeout": 20}
    with NamedTemporaryFile(mode="w") as cert:
        if uri.startswith("https://") and os.environ.get("MILVUS_CA_CERT"):
            cert.write(os.environ["MILVUS_CA_CERT"])
            cert.flush()
            options.update(secure=True, server_pem_path=cert.name)
        client = MilvusClient(**options)
        try:
            yield client
        finally:
            client.close()


def _require_collection(binding, layout_config=None):
    with _milvus_client() as client:
        if not client.has_collection(binding["collection_name"], timeout=20):
            if layout_config is not None:
                raise UnavailableLayout("The trial collection no longer exists")
            raise MissingMilvusCollection("The exported Milvus collection no longer exists")
        if layout_config is not None:
            _check_layout(client, binding["collection_name"], layout_config)


def manage_index(job):
    import re

    name = job["layout"]["collection_name"]
    if not re.fullmatch(r"ai4rag_trial_[a-f0-9]{32}", name):
        raise ValueError("Invalid trial collection name")
    receipt = Path(job["receipt"])
    if job["operation"] == "drop":
        if receipt.exists():
            owner = json.loads(receipt.read_text())
            with _milvus_client() as client:
                if client.has_collection(name, timeout=20):
                    actual = client.describe_collection(name, timeout=20)["collection_id"]
                    if owner != {"name": name, "id": actual}:
                        raise ValueError("Collection ownership has changed")
                    client.drop_collection(name, timeout=60)
            receipt.unlink()
        return {}
    if job["operation"] != "build":
        raise ValueError("Unknown index operation")

    from ai4rag.rag.chunking.langchain_chunker import LangChainChunker
    from ai4rag.rag.embedding.openai_model import OpenAIEmbeddingModel, OpenAIEmbeddingParams
    from ai4rag.rag.vector_store import get_vector_store, get_vector_store_config
    from docling_core.types.doc import DoclingDocument
    from pydantic import ValidationError

    parent = Path(job["parent"])
    config = json.loads(parent.read_text())
    model = _agent(parent).foundation_model
    embedding = config["embedding"]
    embedder = OpenAIEmbeddingModel(client=model.client, model_id=embedding["model_id"],
                                    params=OpenAIEmbeddingParams(embedding_dimension=embedding["dimension"],
                                                                 context_length=embedding.get("context_length")))
    layout = job["layout"]
    splitter = LangChainChunker(method=layout["method"], chunk_size=layout["chunk_size"],
                                chunk_overlap=layout["chunk_overlap"])
    total = 0
    corpus = hashlib.sha256()
    start = perf_counter()
    with _milvus_client() as client:
        if client.has_collection(name, timeout=20):
            raise ValueError("Trial collection name is already in use")
        try:
            store = get_vector_store(embedding_model=embedder, config=get_vector_store_config("milvus"),
                                     collection_name=name)
        finally:
            # Also claim a partial collection if the SDK failed after creating it.
            if client.has_collection(name, timeout=20):
                identity = client.describe_collection(name, timeout=20)["collection_id"]
                receipt.write_text(json.dumps({"name": name, "id": identity}))
        with store:
            for key, path in sorted(job["documents"]):
                data = Path(path).read_bytes()
                corpus.update(hashlib.sha256(key.encode()).digest())
                corpus.update(hashlib.sha256(data).digest())
                try:
                    doc = DoclingDocument.model_validate_json(data)
                except ValidationError as exc:
                    raise UnavailableLayout(
                        f"docling-core {version('docling-core')} could not read the exported document {key}"
                    ) from exc
                doc.name = key
                chunks = splitter.split_documents([doc])
                if not chunks:
                    raise UnavailableLayout("A source document yielded no chunks")
                for i in range(0, len(chunks), 32):
                    store.add_documents(chunks[i:i + 32])
                total += len(chunks)
            client.flush(name, timeout=120)
            if int(client.get_collection_stats(name, timeout=20)["row_count"]) != total:
                raise UnavailableLayout("The rebuilt row count differs from the number of chunks")
    return {"documents": len(job["documents"]), "corpus_sha256": corpus.hexdigest(),
            "chunks": total, "build_seconds": round(perf_counter() - start, 3)}


def _agent(config, check_layout=False):
    from agentic_rag.agent import create_rag  # installed from the exported starter kit

    previous = os.environ.get("AGENT_CONFIG_B64")
    data = config.read_bytes()
    os.environ["AGENT_CONFIG_B64"] = base64.b64encode(data).decode()
    try:
        settings = json.loads(data)
        binding = settings["vector_store"]
        if binding["provider_type"] == "milvus":
            _require_collection(binding, settings if check_layout else None)
        return create_rag()
    finally:
        if previous is None:
            os.environ.pop("AGENT_CONFIG_B64", None)
        else:
            os.environ["AGENT_CONFIG_B64"] = previous


def _generate(agent, question, source_usage=None):
    result = agent.generate(question)
    chunks = result["reference_documents"]
    if source_usage is not None:
        source_usage.append(sum(c.metadata.get("source_passage_completed") is True for c in chunks))
    return dict(answer=result["answer"], contexts=[c.text for c in chunks],
                context_ids=[c.metadata["document_id"] for c in chunks])


def score(rows):
    """Use the producer's evaluators and overall-score aggregation directly."""
    from ai4rag.evaluator.base_evaluator import EvaluationData
    from ai4rag.evaluator.custom_metrics import calculate_overall_score
    from ai4rag.evaluator.metric import Metrics
    from ai4rag.evaluator.unitxt_evaluator import UnitxtEvaluator

    data = [EvaluationData(**row) for row in rows]
    metrics = [Metrics.ANSWER_CORRECTNESS, Metrics.FAITHFULNESS, Metrics.CONTEXT_CORRECTNESS]
    result = UnitxtEvaluator().evaluate_metrics(data, metrics)
    calculate_overall_score(result)
    means = {m["name"]: m["scores"]["mean"] for m in result["metrics"]}
    per_question = {q["question_id"]: {m["name"]: m["value"] for m in q["metrics"]}
                    for q in result["question_scores"]}
    return means, per_question


def evaluate_rows(rows, config=None, check_layout=False):
    source_usage = []
    generation_seconds = None
    if config is not None:
        agent = _agent(config, check_layout)
        start = perf_counter()
        rows = [dict(row, **_generate(agent, row["question"], source_usage)) for row in rows]
        generation_seconds = round(perf_counter() - start, 3)
    means, by_question = score(rows)
    cases = [dict(row, scores=by_question[row["question_id"]]) for row in rows]
    for row, count in zip(cases, source_usage):
        row["source_passages_used"] = count
    usage = {}
    if config is not None and hasattr(agent.retriever, "applied"):
        usage = {"model_calls": agent.retriever.calls, "changed_retrievals": agent.retriever.applied}
    return {"means": means, "cases": cases, "generation_seconds": generation_seconds, "passage_tool_usage": usage,
            "versions": {p: version(p) for p in ("ai4rag", "unitxt")}}


if __name__ == "__main__":
    # The caller runs this file in the unpacked starter kit's working directory.
    sys.path.insert(0, str(Path.cwd() / "src"))
    request, result = map(Path, sys.argv[1:])
    try:
        job = json.loads(request.read_text())
        if "operation" in job:
            scores = manage_index(job)
        else:
            scores = evaluate_rows(job["rows"], Path(job["config"]) if job["config"] else None, job.get("check_layout", False))
        result.write_text(json.dumps(scores, allow_nan=False))
    except Exception as exc:
        # SDK exception bodies and subprocess logs may contain connection details.
        status = getattr(exc, "status_code", None)
        result.write_text(json.dumps({"error": type(exc).__name__, "http_status": status if type(status) is int else None,
                                      "layout_reason": str(exc) if isinstance(exc, UnavailableLayout) else None}))
        sys.exit(1)


