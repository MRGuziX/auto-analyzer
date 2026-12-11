# Improve a selected AutoRAG pattern

Run 4's highest-ranked pattern scored **0.8369** on the 25 optimization questions. Adding a session index and an extractive reader raised the score to **0.8697** on those same questions. This is a development replay. The lookup rules and excerpt selection were developed using this run.

| AI4RAG metric | Pattern1 | With session index | Change |
| --- | ---: | ---: | ---: |
| Answer correctness | 0.7130 | 0.7536 | +0.0406 |
| Faithfulness | 0.8244 | 0.8555 | +0.0311 |
| Context correctness | 0.9733 | 1.0000 | +0.0267 |
| Overall score | 0.8369 | 0.8697 | +0.0328 |

## What changed

Pattern1 uses recursive 512-token chunks with 32-token overlap, BGE-M3 embeddings, five hybrid Milvus hits with a 0.5 weighted ranker, and an agentic Qwen3-8B model at temperature 0.2. The search space in this run only exposed recursive chunking. Each of the four source documents contains an entire conference day. A correct document key can point to a biography, a different session, or the right abstract.

Auto-analyzer builds a companion SQLite FTS5 index with one record per titled session that has an abstract. There are 418 records. Each preserves the original document key, session type, title and abstract. On an English single-turn session-content question, BM25 weights the title four times as heavily as the abstract and filters by explicitly requested lab, workshop or keynote type. A clear match yields a short extract from the abstract. Ambiguous matches, other questions, chat history and explicit system instructions follow the exported agent. The candidate can use the existing Milvus collection as soon as it is deployed. Building the companion index requires only the source Markdown.

Four questions took the new path. Three overall scores improved and one fell. The production-ML answer gained PyTorch Distributed, Kubeflow Trainer, Spark, Feast and Slurm and rose from **0.4938 to 0.9487**. The Community Day answer identified vLLM, PyTorch, llm-d, Kubeflow and KServe in place of Linux products from a speaker biography. The Ansible 2.21 answer fell from **0.9634 to 0.9524**. The 21 fallback rows reuse the exported answers and contexts.

Unitxt computes answer correctness as token recall against the best matching reference, faithfulness as token precision against retrieved passages, and context correctness as reciprocal rank of the first expected source document. Exact excerpts score highly on faithfulness by construction. The original benchmark's references enter only the evaluator, and every baseline row must reproduce the exported scores. Review the paired answers alongside the figures. The existing Ragas diagnostic samples up to six examples across candidates. [Unitxt metric definitions](https://github.com/IBM/unitxt/tree/1.26.10/src/unitxt/catalog/metrics/rag/external_rag) · [AI4RAG evaluator](https://github.com/IBM/ai4rag/blob/dc1b096e138bfe66012c9dd6f4566ed386633bb9/ai4rag/evaluator/unitxt_evaluator.py)

## Reproduce the replay

From auto-analyzer, use a Python environment with the producer's AI4RAG evaluators and this repo's base dependencies. The sibling AI4RAG checkout environment reproduced all saved run-4 scores with Unitxt 1.26.10. Choose a fresh output directory for each trial.

```bash
../ai4rag/.venv/bin/python -m auto_analyzer improve \
  --artifacts experiments_artifacts/succeed/run4 \
  --documents data/rh_summit/documents \
  --benchmark data/rh_summit/benchmark_data_hermetic.json \
  --output reports/my-index-trial
```

`replay.json` includes per-question answers, document keys, scores, deltas, source hashes and evaluator versions. `sessions.sqlite` and the new `starter_kit.zip` contain the candidate used in the replay. The source export supplies its exact benchmark through `documents-discovery/*/test_data`. The local 10-question file uses different references and a different key prefix. Of the 30 questions in the hermetic file, 15 overlap run 4. `holdout.json` contains the other 15. Filtering compares normalized question text, so paraphrases still need review.

## How this fits the OpenShift pipeline

The optimization experiment is a KFP run on OpenShift Data Science Pipelines. Its arguments include S3 paths and secret names for documents and benchmark, MaaS and database secret names, model IDs, a search preset, pattern limit and objective. Document discovery stages the benchmark and document descriptor. Text extraction produces Docling documents. Search-space preparation and model preselection feed the optimization component, which uses AI4RAG to index, generate answers, evaluate patterns and package the winner. The KFP client can submit a compiled package or an installed pipeline and version with `run_pipeline`. Auto-analyzer starts from the resulting artifacts. [Optimization pipeline](https://github.com/MRGuziX/pipelines-components/blob/e027d2a6e5c4b3849d4f423a61309430273e4870/pipelines/training/autorag/documents_rag_optimization_pipeline/pipeline.py) · [Winner packaging](https://github.com/MRGuziX/pipelines-components/blob/e027d2a6e5c4b3849d4f423a61309430273e4870/components/training/autorag/rag_templates_optimization/component.py)

OpenShell serves the starter kit behind its authenticated `/v1/responses` route. The kit constructs the AI4RAG agent using the MaaS and database connections. The generated session kit includes the SQLite index in its Python wheel and uses separate default sandbox, image, route and client-token names. Its README covers gateway registration, `make refresh-certs`, `make build-openshell` and `make deploy-openshell`. The run-4 input kit declares AI4RAG >=0.25.4 but its lockfile records 0.18.0. Follow its lock-refresh step once and use the same resolved AI4RAG and model versions in both arms. [OpenShell gateway setup](https://github.com/MRGuziX/pipelines-components/blob/e027d2a6e5c4b3849d4f423a61309430273e4870/scripts/setup-openshell-gateway.sh)

## Measure a native Milvus rebuild separately

To test the effect of reindexing alone, submit the installed **documents-indexing-pipeline** with the generated `indexing-parameters.json` as its KFP arguments. The file uses the winner's source prefix, secrets, embedding model and chunk size. It requests Docling hybrid chunking with overlap zero and allocates a fresh Milvus collection name. This is a new standalone indexing run. The exported deployment override list only allows data location, batch size and collection changes. The generated `native-agent_config.json` points the original agent at the new collection, with the original prompt, ranker and generator. This alternative has no measured score until the indexing job succeeds and both agents answer the same questions. [Indexing pipeline](https://github.com/MRGuziX/pipelines-components/blob/e027d2a6e5c4b3849d4f423a61309430273e4870/pipelines/data_processing/autorag/documents_indexing_pipeline/pipeline.py) · [Chunker selection](https://github.com/MRGuziX/pipelines-components/blob/e027d2a6e5c4b3849d4f423a61309430273e4870/components/data_processing/autorag/documents_indexing/component.py)

```python
import json
from pathlib import Path

# Use your authenticated KFP client and the installed indexing pipeline version.
arguments = json.loads(Path("reports/my-index-trial/indexing-parameters.json").read_text())
run = client.run_pipeline(
    experiment_id=experiment_id,
    job_name="pattern1-docling-index",
    pipeline_id=indexing_pipeline_id,
    version_id=indexing_version_id,
    params=arguments,
)
```

## Validate on fresh questions

Run the following in a workbench or job with the exported kit's `agentic_rag` package and AI4RAG evaluators installed, this repo on the Python path, and the same MaaS and Milvus connections as the original agent. The evaluator calls the kit's `create_rag().generate(question)` so it can capture the ordered chunks and source IDs for Unitxt. The public Responses API returns the answer text and omits the chunk IDs required for these metrics.

```bash
python -m auto_analyzer holdout --experiment reports/my-index-trial \
  --variant sessions --output reports/my-index-trial/holdout-sessions.json

# After the native indexing KFP run succeeds
python -m auto_analyzer holdout --experiment reports/my-index-trial \
  --variant native --output reports/my-index-trial/holdout-native.json
```

The session experiment generates a fresh baseline for every question and shares its output on identical fallback paths. The native experiment generates both arms for every question. Compare the paired overall scores, answer correctness, individual regressions and source passages before promoting a candidate. If both variants are selected using these 15 questions, reserve another fresh set for a final estimate.
