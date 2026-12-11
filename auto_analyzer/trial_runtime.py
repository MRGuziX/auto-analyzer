"""Run with the exported kit runtime so inference and scoring use its dependencies."""

import base64
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


class MissingMilvusCollection(ValueError):
    """The winner's original index must exist before constructing its retriever."""


def _require_collection(binding):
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
            if not client.has_collection(binding["collection_name"], timeout=20):
                raise MissingMilvusCollection("The exported Milvus collection no longer exists")
        finally:
            client.close()


def _agent(config):
    from agentic_rag.agent import create_rag  # installed from the exported starter kit

    previous = os.environ.get("AGENT_CONFIG_B64")
    data = config.read_bytes()
    os.environ["AGENT_CONFIG_B64"] = base64.b64encode(data).decode()
    try:
        binding = json.loads(data)["vector_store"]
        if binding["provider_type"] == "milvus":
            _require_collection(binding)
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


def evaluate_rows(rows, config=None):
    source_usage = []
    if config is not None:
        agent = _agent(config)
        rows = [dict(row, **_generate(agent, row["question"], source_usage)) for row in rows]
    means, by_question = score(rows)
    cases = [dict(row, scores=by_question[row["question_id"]]) for row in rows]
    for row, count in zip(cases, source_usage):
        row["source_passages_used"] = count
    return {"means": means, "cases": cases,
            "versions": {p: version(p) for p in ("ai4rag", "unitxt")}}


if __name__ == "__main__":
    # The caller runs this file in the unpacked starter kit's working directory.
    sys.path.insert(0, str(Path.cwd() / "src"))
    request, result = map(Path, sys.argv[1:])
    try:
        job = json.loads(request.read_text())
        scores = evaluate_rows(job["rows"], Path(job["config"]) if job["config"] else None)
        result.write_text(json.dumps(scores, allow_nan=False))
    except Exception as exc:
        # SDK exception bodies and subprocess logs may contain connection details.
        status = getattr(exc, "status_code", None)
        result.write_text(json.dumps({"error": type(exc).__name__, "http_status": status if type(status) is int else None}))
        sys.exit(1)


