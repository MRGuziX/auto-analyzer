# Auto-analyzer: research and POC options

Research date: **12 November 2026**. Audience: engineers and product stakeholders new to LLM-based run analysis.

Status: the standalone analyzer is implemented with Pydantic, HTTPX, and python-dotenv. Its facts-only path has been checked against the supplied run1 bundle, and automated tests cover synthetic exports and mocked endpoint responses. A real MaaS explanation and human review are still pending; no model approaches have been benchmarked. See the [setup and CLI instructions](README.md).

**13 November artifact update:** a successful AutoRAG export is now available locally. The [run1 artifact review](docs/RUN1_ARTIFACT_REVIEW.md) examines its 13 documents, 11 benchmark questions, four exported patterns, per-question results, conversations, and pipeline evidence. It validates concrete reuse opportunities and metric limitations; this is artifact analysis, not an analyzer benchmark.

**16 November POC scope:** the immediate deliverable is a minimal standalone CLI using the current local artifacts and one model endpoint. The [implementation plan](docs/MINIMAL_POC_PLAN.md) specifies what is needed, why, implementation order, and completion checks. It defers cross-repository/platform integration, AutoML coverage, and additional evaluators, including Ragas, until after the first report. This narrower scope takes precedence over the broader experiments below for the initial POC.

Reading guide: start with [the proposal](#1-proposed-direction) and [the glossary](#2-terms-to-learn-first). Use [the inventory](#3-what-is-already-present-locally) for reuse decisions, [the comparisons](#4-state-of-the-art-approaches-worth-comparing) for the team discussion, and [the experiment plan](#8-poc-experiments-to-propose-after-team-feedback) for POC planning.

## 1. Proposed direction

Build a library that reads the outputs of a completed AutoML or AutoRAG run, computes diagnostic facts, and uses an LLM to explain those facts and propose the next experiment. Each finding should point to the artifact that supports it. A completed run can succeed technically while producing a poor model; that is a first-class use case.

**Start with existing JSON artifacts, deterministic diagnostics, and one structured LLM response.** Compare this with an existing MLflow capability before investing in a larger agent framework. Add retrieval of documentation or an agent that selects diagnostic tools only when experiments demonstrate a benefit.

The most valuable reusable assets are already close to this project: AI4RAG evaluation exports, AutoGluon diagnostic artifacts, pipeline status artifacts, and MLflow tracking integration. The new work is translating that evidence into consistent, useful explanations across AutoML and AutoRAG.

Proposed initial stack:

| Responsibility | Initial choice | Reason |
| --- | --- | --- |
| Input and report contracts | Pydantic | Validate artifact adapters and a predictable report schema. |
| Analysis | Python, pandas, scikit-learn where needed | Compute numbers and diagnostic checks reproducibly. |
| Existing run evidence | AI4RAG and pipeline artifact adapters | Reuse results without rerunning optimization or importing the full training stack. |
| LLM access | Small endpoint adapter; HTTPX is one option | Use an available self-hosted model endpoint; keep transport replaceable. |
| Explanation | One bounded prompt returning a validated report | Establish usefulness, cost, and reliability before adding orchestration. |
| Output | JSON plus Markdown | JSON for integration and evaluation; Markdown for people and demos. |
| Tracking | Existing MLflow deployment, if available | Preserve analysis provenance without immediately adding another service. |

This table describes the broader research direction. The implemented first POC uses the narrower stack documented in [README.md](README.md). License evidence and alternatives appear below.

### What the output should answer

1. What happened, and which candidate was selected?
2. Which parts worked well or poorly, and for which examples or groups?
3. What is the evidence for each problem?
4. What are the plausible explanations, and what evidence is missing?
5. What should the user try next, why, and how should they measure success?

Keep **observations**, **hypotheses**, and **validated causes** separate. A low retrieval score supports investigating retrieval. It does not establish that an embedding model caused the problem. A controlled follow-up experiment is needed to strengthen that conclusion.

## 2. Terms to learn first

Read the first table before comparing frameworks. The other tables explain terms used later in this document.

### Foundations

| Term | Plain-language meaning | Why it matters here |
| --- | --- | --- |
| LLM, or large language model | A model that generates text from an input. | Writes the explanation and proposals. |
| Prompt | Instructions and evidence sent to the LLM. | Determines the requested report and boundaries. |
| Token / context window | A unit of model input or output / the amount that fits in one request. | Large run histories require selection and aggregation. |
| Inference | Running a trained model to obtain an answer. | The analyzer needs inference, initially without training its own LLM. |
| AutoML | Automatic search over predictive models and their settings. | The inspected pipelines use AutoGluon for tabular and time-series tasks. |
| RAG | Retrieve relevant source passages, then generate an answer using them. | Retrieval and generation can fail independently. |
| AutoRAG | Automatic search over RAG configurations. | AI4RAG explores configurations and evaluates them. |
| Run / trial / artifact | One workflow execution / one candidate evaluation / a saved output. | These identify the evidence being explained. |
| Hyperparameter / HPO | A setting chosen outside model fitting / searching for good settings. | Examples include chunk size, retrieval count, and model settings. |
| Ground truth / reference | An expected answer, label, or relevant document used for evaluation. | Some conclusions cannot be checked without it. |
| Baseline | A simple reference approach evaluated alongside a proposed solution. | Shows whether added complexity actually helps. |

### LLM application design

| Term | Plain-language meaning | Why it matters here |
| --- | --- | --- |
| Structured output / JSON Schema | An answer constrained to named fields and types. | Enables validation and downstream integration. Correct structure does not guarantee correct claims. |
| Grounding / provenance | Connecting a statement to evidence / recording where that evidence came from. | Findings need artifact locations, record IDs, and model or prompt versions. |
| Hallucination | A generated claim that lacks support or is incorrect. | A fluent root-cause story can still be wrong. |
| Tool calling | The model requests a named function with structured arguments. | Could request a particular diagnostic or artifact later. |
| Agent | A model-driven loop that chooses actions or tools. | Useful when investigation requires different steps for different runs. |
| Workflow / state machine | Explicit steps and rules for moving between them. | Often sufficient for a predictable post-run report. |
| Embedding / vector search | Representing text numerically / finding semantically similar text. | An optional way to retrieve relevant troubleshooting documentation. |
| Reranking | Reordering retrieved passages with a second scoring step. | A possible retrieval improvement, with added cost and latency. |
| LLM-as-a-judge | Using another model to score an answer or report. | Scales evaluation but needs calibration against human reviewers. |
| Trace / span | A record of an execution / one operation within it. | Helps explain tool failures, repeated calls, and latency. |
| MCP | A protocol for exposing tools and data to model applications. | A possible future integration interface; unnecessary for the first file-based POC. |
| Prompt injection | Instructions hidden inside material supplied as evidence. | Logs and documents must be treated as data, not as authority to operate the system. |

### Diagnosis and evaluation

| Term | Plain-language meaning | Why it matters here |
| --- | --- | --- |
| Answer correctness | Whether the answer agrees with a valid reference. | A key RAG outcome measure. |
| Faithfulness | Whether claims in an answer are supported by the supplied context. | A faithful answer can still repeat incorrect source material. |
| Context precision / recall | How much retrieved context is useful / how much needed evidence was retrieved, under the chosen metric definition. | Helps distinguish noisy retrieval from missing evidence. |
| Classification precision / recall | How many predicted positives are correct / how many actual positives were found. | Different from RAG context precision and recall. |
| Confusion matrix / decision threshold | Counts of predicted versus actual classes / the cutoff used to select a class. | Supports class-specific diagnosis and threshold proposals. |
| Residual / backtesting | Prediction error / evaluation on historical forecasting windows. | Helps locate forecasting failures by time, horizon, or series. |
| Feature importance / SHAP | Measures of feature influence on model behavior / attributions for predictions. | Explains predictive behavior; does not establish real-world causation. |
| Data leakage | Evaluation information influences training or model selection. | Produces misleading performance estimates. |
| Slice analysis | Evaluate a subset, such as one language or customer group. | Aggregate performance can hide systematic failures. |
| Data drift | A change in data distribution between reference and comparison data. | Requires comparable datasets; a single score cannot establish drift. |
| Confidence interval | An interval describing sampling uncertainty under a stated method. | Helps avoid overinterpreting small differences. |
| Ablation / controlled experiment | Remove or change a component while holding other factors fixed. | Tests a proposed explanation. |
| Pareto frontier | Options for which improving one objective requires worsening another. | Useful when balancing quality, latency, and resource use. |
| Abstention | Explicitly reporting insufficient evidence. | An essential valid outcome for an analyzer. |

## 3. What is already present locally

This inventory is based on source inspection, not an installed-environment audit or a live cluster inspection. Paths below are relative to this repository and assume the repositories remain siblings. The directory on disk is **`pipelines-components`**, with a plural `pipelines`.

| Repository | Observed state | Role and reuse |
| --- | --- | --- |
| `auto-analyzer` | [pyproject.toml](pyproject.toml): Python `>=3.13`, Pydantic, HTTPX, python-dotenv; pytest for development. The [standalone package](auto_analyzer) reads saved exports. No project license file was found. | A new consumer of completed-run evidence, with no imports from sibling repositories. |
| [IBM/ai4rag](https://github.com/IBM/ai4rag) | Local HEAD `5ee20fd950982c18f55a949d9b88b034fbdce0a9`; source version `0.25.4`; Python `>=3.12,<3.14`; Apache-2.0. | RAG configuration search, evaluators, result contracts, artifact export, and model/store interfaces. |
| [kubeflow/pipelines-components](https://github.com/kubeflow/pipelines-components) | Local HEAD `2caf7c4fcc4db227bf0e7530a0cd79593b29a30b`; Python project declares `>=3.11`; Apache-2.0. | AutoML and AutoRAG components, artifact layouts, stage status, and MLflow integration. |

Local evidence: [AI4RAG package metadata](../ai4rag/pyproject.toml), [AI4RAG version](../ai4rag/ai4rag/__init__.py), [AI4RAG license](../ai4rag/LICENSE), [pipeline package metadata](../pipelines-components/pyproject.toml), and [pipeline license](../pipelines-components/LICENSE). HEAD identifiers identify the inspected checkouts; they do not establish which version is deployed in a cluster.

### 3.1 Relevant dependency inventory

These versions are declarations in the inspected files, **not recommendations to install these exact versions in auto-analyzer**.

| Area | Observed dependencies | Potential reuse |
| --- | --- | --- |
| RAG evaluation | AI4RAG: `unitxt~=1.26.1`, `ragas>=0.3,<0.5`; custom and LLM-judge evaluator implementations. | Read existing metric outputs first. Reuse evaluator adapters for optional new measurements later. |
| Data and schema | AI4RAG: `pandas==2.2.*`, `scikit-learn==1.8.*`, `pydantic==2.11.*`. | Artifact normalization, tabular comparisons, diagnostics, schema validation. |
| Model calls and composition | AI4RAG: `openai~=2.53.0`, `langchain>=1.4,<2`, `langchain-openai>=1.6,<2`, `langchain-text-splitters~=1.1.0`, `langchain-community<0.4.2`. | Existing endpoint and text-processing integration patterns. Their presence does not require this project to import them. |
| Documents | AI4RAG: `docling-slim[feat-chunking]~=2.145.0`; optional extraction extras. | Read document structure and chunk metadata when investigating ingestion quality. |
| Stores and artifacts | AI4RAG: `boto3>=1.28`, `pymilvus[milvus-lite]~=3.0.1`, `pgvector~=0.5.0`, `asyncpg>=0.29`, `neo4j~=6.3.0`, `neo4j-graphrag>=1.0,<2`. | Read authorized object-store artifacts; reuse an existing retrieval backend if needed. |
| Optimization/runtime support | AI4RAG also declares `pygam`, `multiprocess`, `nest-asyncio`, and `certifi`. | Mostly upstream concerns; no initial need to copy the optimization runtime into the analyzer. |
| AutoRAG pipeline runtime | `ai4rag[text-extraction]==0.25.3`, `kfp==2.17.0`, `mlflow-skinny~=3.16.0`. | Pipeline integration and experiment metadata. |
| AutoML pipeline runtime | AutoGluon tabular and time-series `1.6.3+rhaiv.2`, `pandas==2.2.3`, `mlflow-skinny~=3.16.0`, KFP `2.17`, plus XGBoost, Ray and other runtime dependencies. | Reuse saved diagnostics and model metadata; avoid requiring the analyzer to load trained predictors initially. |

Sources: [AI4RAG dependencies](../ai4rag/pyproject.toml), [AutoRAG runtime requirements](../pipelines-components/pipelines/training/autorag/documents_rag_optimization_pipeline/requirements.in), and [AutoML runtime requirements](../pipelines-components/pipelines/training/automl/autogluon_tabular_training_pipeline/requirements.in).

Two compatibility details need attention during POC setup:

- The local AI4RAG source says `0.25.4`, while the inspected AutoRAG pipeline pins `0.25.3`. Test against real artifacts from the deployed version before assuming the local export schema is present there.
- This repository permits Python 3.14 and later through `>=3.13`, while AI4RAG currently excludes 3.14. An in-process AI4RAG dependency would require a compatible Python range. Artifact-based integration avoids that direct coupling, although every chosen analyzer dependency still needs its own compatibility check.

### 3.2 AutoRAG evidence we can reuse

The inspected optimization component writes a directory per RAG pattern containing:

```text
<pattern>/
  pattern.json
  evaluation_results.json
  conversations.json          # Only when conversations are available
  indexing.ipynb
  inference.ipynb
```

`pattern.json` contains configuration and aggregate evaluation data. The per-question export contains the question, reference answers, generated answer, retrieved passages with document keys, and metric records. Conversation IDs and a separate conversation artifact can be present for supported agentic templates.

Useful reuse points:

| Existing source | What it contributes |
| --- | --- |
| [Experiment results](../ai4rag/ai4rag/core/experiment/results.py) | `EvaluationData`/result relationships and per-question serialization. |
| [Evaluator contracts](../ai4rag/ai4rag/evaluator/base_evaluator.py) | Aggregate metric means, interval fields, per-question scores, evaluator and optional judge-model identity. |
| [Metric definitions](../ai4rag/ai4rag/evaluator/metric.py) | Meaning of Unitxt, Ragas, judge, and custom metrics. |
| [Artifact writer in the pipeline component](../pipelines-components/components/training/autorag/rag_templates_optimization/component.py) | The concrete files an integration can read. |
| [Event handlers](../ai4rag/ai4rag/utils/event_handler/event_handler.py) | Existing hooks for publishing pattern results. |
| [Ragas failure classification](../ai4rag/ai4rag/evaluator/ragas_diagnostics.py) | Existing labels such as timeout, context overflow, parse error, and incomplete completion. |
| [Leaderboard rendering](../ai4rag/ai4rag/assets_generator/leaderboard.py) | Existing display and ranking conventions; read JSON for analysis rather than scraping HTML. |

The main diagnostic opportunity is to connect low-scoring examples to configurations and retrieved evidence. Preserve both **metric name and evaluator**: a faithfulness score from Unitxt and one from Ragas are distinct measurements.

An export detail to account for: `create_evaluation_results_json()` currently does not emit `question_id` in each record, although the internal evaluator uses it. Prefer an upstream stable ID when available; otherwise create an ingestion ID tied to the artifact digest and record position. Do not join records across runs using question text alone.

### 3.3 AutoML evidence we can reuse

The inspected tabular training component writes per-model metadata and diagnostic JSON, including:

```text
<model>/
  model.json
  metrics/
    metrics.json
    feature_importance.json
    confusion_matrix.json     # Classification, when available
    curves.json               # Classification curves, when generation succeeds
  predictor/
  notebooks/
```

The feature importance is produced using AutoGluon's permutation-importance API. It is **not an existing SHAP export**. The component computes predictions but does not export a general row-level predictions table in the inspected processing block; it also removes the classification report before writing scalar metrics. Consequently, arbitrary slice analysis may need an additional upstream export or an optional diagnostic job.

The time-series component writes `metrics/metrics.json`, predictor metadata, and an optional `metrics/back_testing.json`. Backtesting export can be skipped after a warning. Its code explicitly distinguishes AutoGluon's raw score signs from normalized backtesting values. The analyzer must preserve score direction and scale; a negative error score is not automatically a failed run.

Sources: [tabular training](../pipelines-components/components/training/automl/autogluon_models_training/component.py), [time-series training](../pipelines-components/components/training/automl/autogluon_timeseries_models_training/component.py), and [backtesting helpers](../pipelines-components/components/training/automl/shared/back_testing.py).

### 3.4 Shared integration assets

Both pipeline families have component status and stage-map support. These can provide stage states and recorded failures. They do not guarantee historical pod logs, resource telemetry, or a complete distributed trace.

Reuse the existing MLflow parent/child-run relationships where present, but handle tracking being disabled or unavailable. An analyzer should also work on an exported directory with no tracking server.

Sources: [AutoML component status](../pipelines-components/components/training/automl/shared/component_status.py), [AutoRAG component status](../pipelines-components/components/training/autorag/shared/runtime_embed/component_status.py), [AutoML MLflow integration](../pipelines-components/components/training/automl/shared/mlflow_tracking.py), and [AutoRAG MLflow integration](../pipelines-components/components/training/autorag/shared/mlflow_tracking.py).

### 3.5 How to reuse without duplicating

Prefer **reading exported contracts** over copying upstream implementation. Add a small adapter for each artifact family and version. Import upstream libraries only when an optional operation genuinely needs them, such as recomputing an evaluation.

Keep the responsibility split explicit:

| Repository | Proposed responsibility |
| --- | --- |
| `ai4rag` | Optimize RAG configurations; export configuration, evaluation, and optional conversation evidence. |
| `pipelines-components` | Execute workflows, publish artifacts and status, and eventually invoke the analyzer as a component. |
| `auto-analyzer` | Normalize evidence, diagnose recorded behavior, explain findings, and produce testable improvement proposals. |

Missing evidence should produce an explicit limitation in the report. For example, no train/validation comparison means insufficient evidence to diagnose overfitting; no source-document inspection means insufficient evidence to confirm an extraction failure.

### 3.6 First exported-run inspection

The [successful run1 review](docs/RUN1_ARTIFACT_REVIEW.md) confirms that the first AutoRAG adapter can work from local files, including benchmark gold document keys, candidate settings, per-question evidence, conversations, component status, and KFP/MLflow references.

Two findings should shape the POC. First, the recorded winner, Pattern1, leads Pattern3 by only 0.0005 on answer correctness across 11 questions; the analyzer should explain the configured objective without presenting the ranking as a demonstrated quality advantage. Second, the exported Unitxt scores match token recall for answer correctness, maximum token precision against a single passage for faithfulness, and reciprocal rank of a gold source document for context correctness. These proxies need explicit implementation identities and interpretation limits; they do not independently establish semantic correctness, hallucination, or passage completeness.

All 132 per-question base scores were reproduced within export rounding, all 44 custom overall scores match the mean of their exported base scores, and all 16 aggregate means match the per-question exports within rounding. This sample can support adapter development and an initial expected-findings checklist. It provides no analyzer performance results and no coverage of failed runs, tabular models, or forecasting.

## 4. State of the art: approaches worth comparing

This is a focused landscape for this use case, not a claim that one framework is universally best. Benefits and drawbacks are engineering assessments unless attributed to a source. Public examples establish capabilities, not measured performance on our runs.

### 4.1 Analysis approaches

| Approach | What it does | Pros | Cons | Position for this project |
| --- | --- | --- | --- | --- |
| Deterministic diagnostic report | Rules and statistics generate findings from artifacts. | Reproducible, inexpensive, easy to test; useful without an LLM. | Limited vocabulary and coverage; rules require maintenance. | Required baseline and source of numeric facts. |
| LLM over selected run evidence | Summarizes diagnostic facts and representative examples. | Small implementation; readable explanations; works with exported artifacts. | Can invent causes; context and output limits; needs evidence validation. | Recommended first candidate. |
| LLM plus retrieval of documentation | Retrieves relevant runbooks and technical documentation alongside run evidence. | Can explain supported settings and link next steps to maintained guidance. | Another retrieval system to evaluate; stale docs or wrong-version advice can mislead. | Add if baseline recommendations lack useful specificity. |
| Bounded tool-using agent | Selects diagnostics or fetches additional evidence within a limited tool set. | Investigates different failure paths without loading everything up front. | More latency, repeated calls, harder reproducibility and evaluation. | Compare after the static report has measurable limits. |
| Multiple specialized agents | Separate roles investigate and combine findings. | Can partition large heterogeneous investigations. | More inference and coordination; consensus is not independent evidence. | Research option, not an initial requirement. |
| Reflective optimization | Proposes changes, evaluates them, and retains useful candidates. | Directly connects proposals to measured improvement. | Requires evaluation budget and isolated validation data; can optimize a flawed metric. | Later experiment stage after explanation quality is established. |

LangGraph supports mixed deterministic and LLM steps with explicit state and control flow. GEPA provides a concrete research example of reflecting on execution feedback to propose and test textual changes. Neither supplies domain-specific AutoML/AutoRAG diagnosis automatically. [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview), [GEPA paper](https://arxiv.org/abs/2507.19457).

### 4.2 Existing products and frameworks closest to our need

**MLflow deserves the first reuse experiment.** Its current documentation describes automatic issue detection that groups recurring problems from recorded traces, tool calls, errors, timing, and assessments. It requires recorded traces, a SQL-backed tracking server with background jobs, and access to a supported model or gateway. Existing experiment metrics alone do not satisfy those requirements. Check availability in our deployed MLflow version and compatibility with an open model endpoint; the current upstream documentation does not establish either. [MLflow issue detection](https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues/).

MLflow also documents an AI Assistant built around coding-agent integrations. That is useful comparative material, but the documented flow includes an external coding-agent subscription. It does not by itself demonstrate a fully open-source, self-hosted analyzer matching this requirement. [MLflow AI Assistant](https://mlflow.org/docs/latest/genai/getting-started/try-assistant/).

| Candidate | License and scope | Reusable capability | Advantages | Limitations / decision |
| --- | --- | --- | --- | --- |
| [MLflow](https://github.com/mlflow/mlflow) | Apache-2.0, [license](https://github.com/mlflow/mlflow/blob/master/LICENSE.txt). | Tracking, GenAI traces, evaluations; investigate issue detection. | Already integrated upstream; potentially reduces custom work. | Existing `mlflow-skinny` integration is not evidence of a deployed server supporting these features. First reuse spike. |
| [LangGraph](https://github.com/langchain-ai/langgraph) | MIT, [license](https://github.com/langchain-ai/langgraph/blob/main/LICENSE). | Explicit branching, retries, persistence, and tool-driven workflows. | Natural fit when investigations need different steps; nearby LangChain experience. | Adds orchestration concepts and dependency surface. Use the OSS library; hosted platform capabilities have separate terms. |
| [Pydantic AI](https://github.com/pydantic/pydantic-ai) | MIT, [license](https://github.com/pydantic/pydantic-ai/blob/main/LICENSE). | Typed outputs, tools, validation, and model-provider adapters. | Close fit for structured reports and Python types. | Another framework to maintain; endpoint compatibility must be tested. Optional if plain Pydantic plus a small adapter is insufficient. |
| [Haystack](https://github.com/deepset-ai/haystack) | Apache-2.0 core; [license](https://github.com/deepset-ai/haystack/blob/main/LICENSE). | Component-based retrieval and LLM pipelines. | Useful if retrieval from a substantial runbook collection becomes central. | Introduces another pipeline abstraction alongside KFP and AI4RAG. Lower initial reuse than artifact adapters. |
| [DSPy](https://github.com/stanfordnlp/dspy) | MIT, [license](https://github.com/stanfordnlp/dspy/blob/main/LICENSE). | Programs and optimizers for metric-driven LLM behavior. | Could optimize report prompts against a labeled evaluation set. | Needs a good metric and held-out cases; not an existing run-analysis engine. Later candidate. |
| [GEPA](https://github.com/gepa-ai/gepa) | MIT, [license](https://github.com/gepa-ai/gepa/blob/main/LICENSE). | Reflection and evaluation-driven improvement of textual parameters. | Relevant to testing prompt or configuration proposals. | Repeated trials cost compute; gains on published tasks do not establish gains here. Later candidate. |

Pydantic AI's output validation is relevant to the report contract, but an evidence checker is still needed to verify referenced artifacts and numbers. [Structured-output documentation](https://ai.pydantic.dev/output/).

### 4.3 Evaluation and explainability libraries

These tools address different layers. RAG scoring, predictive-model explanation, and explanation of an entire optimization run are distinct tasks.

| Library | OSS license | What we could reuse | Pros | Cons / limitations |
| --- | --- | --- | --- | --- |
| [Unitxt](https://github.com/IBM/unitxt) | Apache-2.0, [license](https://github.com/IBM/unitxt/blob/main/LICENSE). | Existing AI4RAG metrics and evaluation recipes. | Already integrated; preserves upstream measurement semantics. | A metric is evidence, not a complete diagnosis. Evaluation recipes can have their own data/model requirements. |
| [Ragas](https://github.com/vibrantlabsai/ragas) | Apache-2.0, [license](https://github.com/vibrantlabsai/ragas/blob/main/LICENSE). | Faithfulness, answer relevance, and context metrics already supported by AI4RAG. | Useful separation of RAG quality dimensions. | Judge cost and variation; not every metric is reference-free. Preserve pinned API and evaluator identity. |
| [RAGChecker](https://github.com/amazon-science/RAGChecker) | Apache-2.0, [license](https://github.com/amazon-science/RAGChecker/blob/main/LICENSE). | Claim-level diagnosis of retrieval and generation. | Especially relevant when a single answer score hides distinct failure modes. | More evaluation work and model calls; benchmark the diagnostic benefit on a small sample first. |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | BSD-3-Clause, [license](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING). | Classification metrics, calibration diagnostics, and permutation importance. | Established deterministic analysis building blocks. | Requires the appropriate labels and predictions; many upstream artifacts are aggregate-only. |
| [SHAP](https://github.com/shap/shap) | MIT, [license](https://github.com/shap/shap/blob/master/LICENSE). | Global and individual prediction explanations. | Useful if users need to understand an individual model decision. | Extra model/data access and compute; ensembles need compatible explainers. Attribution is not causal proof or a complete run diagnosis. |
| [Evidently](https://github.com/evidentlyai/evidently) | Apache-2.0, [license](https://github.com/evidentlyai/evidently/blob/main/LICENSE). | Data quality, distribution comparison, and model-quality reports. | Useful structured evidence for tabular and later monitoring scenarios. | Needs reference/current datasets or labeled predictions; adds overlap if only existing metrics are required. |
| [TrustyAI](https://github.com/trustyai-explainability/trustyai-explainability) | Apache-2.0, [license](https://github.com/trustyai-explainability/trustyai-explainability/blob/main/LICENSE). | Explainability and fairness tooling, including library and service interfaces. | Relevant ecosystem integration to discuss with RHOAI stakeholders. | Confirm which APIs and deployment are available in the target environment; not a ready-made post-run narrative analyzer. |

For the first POC, consume existing Unitxt/Ragas outputs and AutoGluon permutation importance. Add a new evaluator only to answer a diagnostic question the existing evidence cannot resolve.

### 4.4 Observability choices and license exclusions

| Option | License boundary | Benefit | Cost or limitation |
| --- | --- | --- | --- |
| Existing MLflow | Apache-2.0 upstream. | One place for run lineage, analysis artifacts, and potentially analyzer traces. | Confirm server capabilities, deployment, and artifact access. [Tracing documentation](https://mlflow.org/docs/latest/genai/tracing/). |
| [Langfuse OSS core](https://github.com/langfuse/langfuse) | MIT outside separately licensed enterprise directories. | LLM-focused trace, prompt, and evaluation workflows. | Adds infrastructure; enterprise functions cannot be assumed available under MIT. Consider only an explicitly OSS deployment scope. [Licensing explanation](https://langfuse.com/handbook/chapters/open-source), [enterprise license](https://github.com/langfuse/langfuse/blob/main/ee/LICENSE). |
| Phoenix main server | Current main license is Elastic License 2.0. | Technically relevant observability and evaluation comparator. | **Excluded from the recommended OSS-only stack** because that license is source-available rather than OSI-approved. Independently licensed subpackages need separate assessment. [Phoenix license](https://github.com/Arize-ai/phoenix/blob/main/LICENSE), [OSI license list](https://opensource.org/licenses). |

A trace collector cannot reconstruct operations that were never recorded. Trace-driven diagnosis would require upstream instrumentation for future runs or an explicit conversion of available records with their limitations preserved.

### 4.5 Optional retrieval and serving building blocks

| Building block | License evidence | When it helps | Tradeoff |
| --- | --- | --- | --- |
| [Docling](https://github.com/docling-project/docling) | MIT, [license](https://github.com/docling-project/docling/blob/main/LICENSE). | Inspect document extraction or prepare runbooks for retrieval. | Parsing and model assets increase packaging; not needed to read existing JSON. |
| [Sentence Transformers](https://github.com/UKPLab/sentence-transformers) | Apache-2.0 code, [license](https://github.com/UKPLab/sentence-transformers/blob/master/LICENSE). | Local embeddings or reranking for documentation retrieval. | Models have separate licenses and memory requirements. |
| [Milvus](https://github.com/milvus-io/milvus) | Apache-2.0, [license](https://github.com/milvus-io/milvus/blob/master/LICENSE). | Reuse an existing vector service for larger documentation collections. | A service to operate; unnecessary for a few runbooks. |
| [pgvector](https://github.com/pgvector/pgvector) | PostgreSQL license, [license](https://github.com/pgvector/pgvector/blob/master/LICENSE). | Add vector search when PostgreSQL is already available. | Requires database operations and retrieval evaluation. |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0, [license](https://github.com/vllm-project/vllm/blob/main/LICENSE). | Serve a compatible model in an environment we control. | Hardware, model architecture, version, and structured-output support need validation. |

Use explicit selection from a small versioned runbook collection as the first retrieval baseline. A vector database is not a prerequisite for grounded explanations.

## 5. What “open source” means for the selection

The proposed software components have open-source licenses in the scopes identified above. Public source code, free hosted access, and self-hosting are different properties. An open-source client does not make the server or model it calls open source.

For a small custom implementation, these additional building blocks have permissive licenses: [Pydantic — MIT](https://github.com/pydantic/pydantic/blob/main/LICENSE), [pandas — BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/main/LICENSE), [HTTPX — BSD-3-Clause](https://github.com/encode/httpx/blob/master/LICENSE.md), and optional [boto3 — Apache-2.0](https://github.com/boto/boto3/blob/develop/LICENSE). AutoGluon itself is [Apache-2.0](https://github.com/autogluon/autogluon/blob/master/LICENSE).

This is a direct-component shortlist, not a complete transitive dependency or container-image audit. At dependency selection, record exact package versions and licenses, optional extras, model revisions, and retained attribution files. This repository will also need its own project license before external distribution; Apache-2.0 is a candidate consistent with the nearby repositories, subject to owner choice.

### Model candidates

The following publisher cards identify weights under Apache-2.0. They are candidates for a local comparison, not proven winners for our task or a complete survey of current releases.

| Model | Why include it | Main question to test |
| --- | --- | --- |
| [IBM Granite 4.0 H Small](https://huggingface.co/ibm-granite/granite-4.0-h-small) | A Granite-family candidate with permissively licensed weights. | Does the target serving stack support it, and does it produce accurate, grounded reports within budget? |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | A second family with Apache-2.0 weights for comparison. | How does it compare on diagnostic accuracy, schema validity, abstention, and latency? |
| [Granite 3.3 8B Instruct](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct) or [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Older reference candidates if these are already served in the available environment. | Is an existing endpoint sufficient, avoiding a new deployment for research? |

Model weight licensing does not establish that the complete training data and process meet a particular definition of open-source AI. If the requirement extends beyond open-source libraries to the entire AI system, the team should define that requirement explicitly. Treat the analyzer model and any additional judge or embedding model as separate selections.

Prefer an existing suitable RHOAI/MaaS endpoint for the POC. Confirm which model and revision it serves; endpoint access by itself does not establish licensing, support status, or performance. No endpoint or GPU availability was verified for this research.

## 6. Research foundations and what they imply

| Primary source | Idea to understand | Implication for this POC |
| --- | --- | --- |
| [Ragas paper](https://arxiv.org/abs/2309.15217), initially 2023 | Evaluate distinct aspects of retrieval and answer generation, including reference-free approaches. | Explain multiple dimensions; do not reduce diagnosis to a leaderboard score. Current metric prerequisites vary. |
| [RAGChecker paper](https://arxiv.org/abs/2408.08067), 2024 | Fine-grained diagnostic metrics for retrieval and generation. | Test whether claim-level evidence improves diagnosis enough to justify extra evaluation. |
| [LLM-as-a-Judge paper](https://arxiv.org/abs/2306.05685), 2023 | Model judgments can have position, verbosity, and self-preference biases. | Calibrate any automatic report judge against human labels and avoid relying on self-scoring. |
| [SHAP paper](https://arxiv.org/abs/1705.07874), 2017 | Feature contributions explain individual predictions. | Keep prediction attribution separate from explaining a search result or validating a root cause. |
| [DSPy paper](https://arxiv.org/abs/2310.03714), 2023 | Optimize composed LLM programs against a metric. | Useful after we have a trustworthy report evaluation set. |
| [GEPA paper](https://arxiv.org/abs/2507.19457), initially 2025, revised 2026 | Reflect on execution feedback to propose and test prompt changes. | A relevant later method for improvements; published gains do not transfer automatically to this workload. |

The practical research question is: **Does a grounded LLM report help someone diagnose a completed run and choose a useful next experiment more accurately or quickly than the existing artifacts and a deterministic report?**

## 7. Proposed architecture

```mermaid
flowchart TD
    A[Completed AutoML or AutoRAG run] --> B[Exported artifacts]
    B --> C[Versioned adapters and evidence IDs]
    C --> D[Deterministic diagnostics and evidence selection]
    D --> E[LLM produces structured findings and proposals]
    R[Optional versioned runbooks] --> E
    E --> V[Validate schema, evidence references, and numeric claims]
    V --> J[JSON and Markdown report]
    J --> H[Human reviews proposed next experiment]
    H --> N[Separate follow-up run measures the hypothesis]
```

The initial analyzer reads files and produces a report. A future pipeline component can call the same library, following the existing pattern of a separate reusable package consumed by `pipelines-components`.

### 7.1 Evidence contract

Normalize different producers into a versioned run bundle with:

- Run identity, task type, terminal status, timestamps, producer versions, and artifact manifest.
- Candidate identities, selection rule, configurations, objective direction, and available resource measurements.
- Metric name, evaluator, judge model where known, value, units/scale, sample count, and uncertainty method where available.
- Per-example evidence when available, with stable local IDs and source locations.
- Component status and recorded failures; optional traces and logs as separate evidence types.
- An explicit list of missing, unavailable, or incompatible artifacts.

Use source artifact digests and JSON paths or record offsets so a reviewer can reproduce a finding. Parse artifacts as data; the initial analyzer does not need to deserialize trained model objects or execute generated notebooks.

### 7.2 Report contract

Each finding should contain:

| Field | Purpose |
| --- | --- |
| `category` and `severity` | Distinguish data, retrieval, generation, evaluation, predictive-model, and runtime problems. |
| `observation` | A measurable fact computed or located in the evidence. |
| `evidence_refs` | Artifact IDs and exact record locations supporting the observation. |
| `hypothesis` | A possible explanation, explicitly distinguished from a confirmed cause. |
| `alternatives` and `missing_evidence` | What else could explain the observation and what is needed to decide. |
| `next_step` | One concrete change or investigation, with scope and prerequisites. |
| `validation_plan` | Baseline, comparison metric, evaluation dataset, and acceptance rule. |
| `expected_effect` and `tradeoffs` | Intended direction of improvement and possible latency, quality, or resource consequences. |

An evidence-sufficiency label can be useful. It should not be presented as a calibrated probability merely because an LLM generated a confidence number. Preserve both machine-readable facts and the narrative.

### 7.3 Example diagnostic rules and their limits

These are proposed checks, not existing analyzer features or universal thresholds.

| Observed evidence | Useful hypothesis or next step | Conclusion to avoid |
| --- | --- | --- |
| Low context recall on examples with valid reference evidence | Investigate missing documents, chunk boundaries, filters, embedding suitability, or retrieval count. | “The embedding model is the root cause.” |
| Adequate retrieved evidence but unsupported answer claims | Inspect the prompt and context usage; compare a constrained-generation variant. | “A larger model will fix the issue.” |
| Evaluation timeout or parse-error records | Investigate the judge endpoint and measurement validity before ranking candidates. | Treating missing scores as evidence of bad generated answers. |
| High overall classification accuracy with poor positive-class recall | Examine class balance, decision threshold, and the cost of false negatives. | Diagnosing imbalance without label counts or assuming oversampling will help. |
| A feature dominates permutation importance | Investigate whether it is available at prediction time and whether its meaning suggests leakage. | Treating feature importance as proof of leakage. |
| Forecast error increases with horizon or differs by series | Check horizon, seasonality, sparse histories, and covariate availability using backtesting data. | Inferring a causal seasonal problem from one aggregate score. |
| A stage failed and status records identify an error | Report the failed stage and recorded reason; request further evidence if needed. | Inferring an out-of-memory kill without termination or resource evidence. |

For any improvement proposal, keep an untouched final evaluation set. Repeatedly choosing changes using the same “test” set turns it into a selection set and can inflate apparent improvement.

## 8. POC experiments to propose after team feedback

The sequence below preserves the requested flow: research, team discussion, POC, demo, then an initiative only if the POC succeeds.

### Experiment matrix

| Experiment | Comparison | What it resolves |
| --- | --- | --- |
| A: Existing evidence | Human reads current leaderboard and artifacts versus deterministic report. | Value of organizing the evidence, before attributing gains to an LLM. |
| B: Narrative value | Deterministic report versus the same facts plus a structured LLM report. | Whether the LLM improves diagnosis and next-step usefulness. |
| C: Existing platform reuse | Custom report versus MLflow issue detection on compatible trace-bearing cases. | Which functions should be reused, extended, or kept custom. |
| D: Grounded guidance | B versus B plus versioned runbook retrieval. | Whether retrieval improves specific, supported recommendations. |
| E: Deeper diagnosis | Existing RAG metrics versus a sampled RAGChecker analysis. | Whether finer-grained evaluation adds actionable evidence. |
| F: Tool use, conditional | Static evidence selection versus bounded diagnostic tool selection. | Whether an agent improves coverage enough to justify cost and complexity. |

Do A and B first. Run C early as a focused compatibility and overlap spike. D–F depend on demonstrated gaps; they are not all required for a successful initial POC.

### Initial dataset

As a planning starting point, collect **20–30 reviewed run bundles**, distributed across healthy and problematic AutoRAG, tabular AutoML, and time-series runs. This is a feasibility sample, not enough to establish production reliability. Include successful runs with weak results, missing artifacts, evaluator failures, and at least a few cases where the correct response is insufficient evidence.

Use a smaller development subset and a held-out evaluation subset. Have two domain reviewers label important observations, plausible explanations, unsupported claims, and useful next steps; resolve disagreements explicitly. Synthetic cases can help exercise known failures, but label them and include real anonymized runs before making claims about operational usefulness.

The first vertical slice can focus on AutoRAG because its per-question exports offer direct evidence. Retain at least one tabular and one forecasting case in the early adapter exercise to detect a schema that is too RAG-specific.

### Measurements and provisional success criteria

The following thresholds are **proposals to agree with the team before evaluating the held-out set**, not established results.

| Measure | How to assess | Proposed POC gate |
| --- | --- | --- |
| Contract validity | Parse and validate reports with a bounded retry policy. | Every evaluated case yields a valid report or an explicit recorded analysis failure; disclose both rates. |
| Evidence integrity | Resolve every evidence reference and compare numeric claims with computed values. | 100% of emitted references resolve; no fabricated numeric claims in accepted reports. |
| Diagnostic precision | Review supported findings divided by all findings; separately record missed important findings. | At least 90% supported findings in the small held-out sample, with sample counts reported. |
| Actionability | Reviewers rate whether a proposal names a feasible change, reason, and validation method. | At least 80% of reports contain a useful specific next step or justified abstention. |
| User benefit | Compare time to an accepted diagnosis and next experiment against current artifacts and baseline A. | A predefined practically useful improvement, provisionally 25% median time reduction. |
| Resource cost | Record wall time, requests, tokens, model revision, and serving configuration. | Meets an agreed budget; do not set a hardware-independent latency claim in advance. |
| Measured improvement | Run selected proposed changes using isolated validation and final evaluation. | At least two documented case studies, including tradeoffs and any unsuccessful proposal. |

Automatic grading can help prioritize reviews, but human review remains necessary in this initial study. Also test sensitivity to different evidence samples and repeated generation; a fluent one-off demo does not establish reliable analysis.

Estimate cost from the workload rather than a hosted token price: artifact processing + optional extra evaluations + report inference. A local model still consumes GPU time. Cap example counts, tool calls, retries, and output tokens, and report the cap settings with results.

## 9. Delivery flow and team presentation

| Stage | Deliverable | Decision or exit condition |
| --- | --- | --- |
| Research | This document; inventory and shortlist; sample artifact request list. | Known reuse opportunities and the largest evidence gaps are explicit. |
| State-of-the-art presentation | Short presentation comparing approaches, licenses, platform overlap, and experiment costs. | Team agrees on scope, evaluation cases, and success criteria. |
| Feedback and discussion | A short decision record with chosen baseline, model endpoint, and excluded options. | POC design reflects feedback; no framework decision rests only on popularity. |
| POC | Adapters, deterministic baseline, structured explanation, evaluation harness, reproducible reports. | Evaluate held-out cases against the agreed gates. |
| In-house and external/RHOAI demo | Reproducible walkthrough and shareable examples with actual evaluation results. | Show value, limitations, and fit with the intended workflow. |
| Initiative, conditional on success | Problem statement, measured benefit, integration proposal, owners, scope, and delivery risks. | Open only if the POC supports investment; otherwise document gaps or stop criteria. |

### Suggested presentation outline

1. User problem: a finished run gives results but still leaves diagnosis and next steps to an expert.
2. Existing evidence: show one AutoRAG pattern and one AutoML model artifact bundle.
3. Landscape: deterministic report, grounded LLM, documentation retrieval, tool-driven investigation, and optimization.
4. Reuse comparison: MLflow overlap; Unitxt/Ragas and AutoGluon evidence; framework choices and license boundaries.
5. Proposal: bounded report generation, explicit evidence references, and testable next steps.
6. Evaluation: baselines, reviewed cases, usefulness, unsupported claims, cost, and failure handling.
7. Decisions needed: initial users, first task family, endpoint/hardware, artifact access, and agreed POC gates.

### Demo story

Use three short cases: a healthy run, a poor-quality run with useful evidence, and a run with missing or failed evaluation. Show the source artifact behind each key finding. For one improvement proposal, show the actual follow-up comparison, including resource or quality tradeoffs. Clearly label example data, measured outcomes, and hypotheses.

For external sharing, use public or approved anonymized artifacts and make the demonstration reproducible without internal object-store credentials. A Markdown report is sufficient for the first demo; a dashboard and automated remediation are separate scope decisions.

## 10. Decisions and unknowns to take into discussion

- Who is the first user: a data scientist selecting the next experiment, or an engineer investigating pipeline execution?
- Are terminal failed/cancelled runs included initially, or only successfully completed runs with quality issues? The input contract can represent all terminal states, but coverage should be agreed.
- Which artifact producer versions are deployed, and can we obtain representative exports from them?
- Which cases require additional row-level predictions, source documents, train/validation statistics, traces, or resource telemetry?
- Is a suitable self-hosted model endpoint available, and what are its model revision, license, hardware, and output-format capabilities?
- Which MLflow server version and features are available, and does upstream issue detection work with our intended model and traces?
- Does “open source” cover libraries only, or also weights, training transparency, runtime, and every infrastructure component?
- Who reviews diagnostic truth and actionability for each task family, and what result would justify opening the initiative?

These unknowns do not prevent an artifact-based first experiment. They determine how broad the eventual diagnosis can be and how much additional evidence collection is required.
