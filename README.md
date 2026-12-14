# Auto-analyzer POC

Auto-analyzer tests whether a change to the winning AutoRAG pattern improves
the experiment's objective. It can run as the final **Analyze Experiment** task
in a MaaS/Milvus `speed` pipeline or work from a downloaded experiment.

## How the final pipeline task works

1. **AutoRAG hands off the experiment artifacts.** After optimization, KFP
   passes the original winning kit, pattern settings and scores, benchmark,
   search space and extracted documents to the launcher. The launcher creates
   a temporary OpenShell sandbox and uploads those inputs.
2. **The sandbox tests up to two changes.** The worker checks the evaluator
   against the archived scores, then runs the original kit for a fresh baseline.
   When a retrieved passage ends before a relevant continuation, it can test a
   source-passage repair first. For other trials it sends the MaaS optimizer a
   compact JSON summary of weak answers, scores, allowed retrieval depths,
   the current prompt and earlier trial results. The model can choose a depth,
   suggest a prompt addition or stop. Each trial starts from the original kit.
3. **The evaluator scores the answers.** The kit's
   RAG agent answers each question using the existing collection. The evaluator
   compares the original and candidate on the same questions. The worker writes
   `report.md` and `report.json` inside the sandbox as the trials run.
   The launcher collects the results and deletes the sandbox.

**Which ZIP do I deploy?** Use the final task's `starter_kit` artifact. A
challenger earns that slot by improving on development and separate validation
questions. Otherwise it contains the original AutoRAG kit. A development
winner awaiting validation is available as `provisional-starter_kit.zip`
inside `analysis_report`. [Measured PatternA example](#summit-kfp-run-with-patterna)

**To run it again**, set `analyze_experiment=true` in KFP or
`ANALIZE_EXPERIMENT=True` in the `autox-ci` test environment. Each run
gets a fresh sandbox. The cluster reuses its gateway and service-account
pull-secret links. On the configured cluster, submit the experiment directly.
[One-time OpenShift setup](docs/kfp-experiment-step.md#controller-and-router-image-pulls) ·
[Submit with an optional holdout](docs/kfp-experiment-step.md#submit-and-check-one-experiment)

**To improve your own pattern**, follow the numbered guide from local artifacts
and `.env` through the OpenShell optimizer, selection decision, image build
and authenticated API check. [Step-by-step OpenShift guide](docs/optimize-and-deploy.md)

**To use the validated Summit PatternD kit already in this workspace**, start at step 4 with
its collected results. PatternD with source-passage retrieval scored **0.6404**
on 30 reserved questions against the original's **0.6217**. The reader used
reconstructed evidence on one of those questions.
[Identify, deploy and check the returned kit](docs/optimize-and-deploy.md#4-identify-exactly-what-qualified-for-deployment)

The `improve` command can also build a candidate index from the original
documents, score it against the exported winner, and package it for OpenShift.
Run 4 includes a worked example and commands for a fresh paired evaluation.
[Index improvement POC](docs/index-improvement.md)

## From local export to selected kit

1. Set `ANALYZER_ARTIFACTS` to the run folder and `ANALYZER_OUTPUT` to a separate
   results directory in `.env`. Run `uv run auto-analyzer tune --plan-only` for
   an offline diagnosis. It ranks the exported patterns by the marked objective,
   checks the winning kit against its `pattern.json`, and compares missing
   reference terms with the passages in its saved answers.
2. For a live trial, supply access to the winner's collection and model
   endpoints. The OpenShift POC supports trusted agentic MaaS/Milvus kits
   scored with AI4RAG's Unitxt metric bundle. Build the launcher, then run
   `uv run --python 3.12 components/optimizer/cluster.py run`. The pipeline
   stages the local files on a temporary PVC and creates an OpenShell sandbox.
   Inside it, the evaluator first reproduces the archived scores, then generates
   a fresh baseline on the same questions.
3. In autonomous mode the optimizer receives weak-case counts, allowed depths
   and the results of its previous decision. When a weak answer has a
   recoverable passage split, the first trial builds a companion source index
   and changes the kit's retriever. Other available actions adjust the passage
   count, append a general system instruction, or stop. Each of the two
   possible trials starts from the original kit. The answer agent
   receives the question and retrieves from the original index. The evaluator
   holds the references.
4. Open `leaderboard.html` for the exported patterns and measured challengers.
   Use `report.md` and the development JSON files to inspect the changes,
   answers and passages. A development winner is provisional. If you supply
   `ANALYZER_VALIDATION_BENCHMARK`, the optimizer compares that one challenger
   with the original on separate questions. Promotion requires a positive
   objective delta on both splits. For the source repair, the questions that
   received a completed passage must also improve on average on each split.
   If the candidate falls short, the user receives the original kit.
5. In the AutoRAG results UI, a validated promotion adds a final **Post-analysis
   leaderboard**. Compare the original winner and its upgrade on the same
   questions, then select **Try this pattern** on the upgraded row to open it
   in the playground. **Download starter kit** retrieves the promoted ZIP.
   [Pipeline and dashboard setup](docs/kfp-experiment-step.md#post-analysis-leaderboard)

The artifact reader and tuning loop select the parent, evaluate candidates and
publish the kit. For a source repair, `source_kit.py` installs the retrieval
adapter and generated corpus lookup into the starter kit. Both the evaluator
and the serving app use the kit's agent factory. The KFP component stages the
export, runs the optimizer inside OpenShell and collects the outputs.
[Tuning loop](auto_analyzer/tune.py) · [Kit builder](auto_analyzer/source_kit.py) ·
[Retrieval adapter](auto_analyzer/source_retriever.py) · [Cluster runner](components/optimizer/cluster.py) ·
[Metric glossary](POC-README.md#learn-the-metrics-used-in-run4)

## Summit KFP run with PatternA

On December 14, 2026, run `2a240e26-3ebf-41aa-bdbe-81110690046f`
completed all three analyzer stages after a retry. AutoRAG selected PatternA
with archived answer correctness of **0.7719**. The analyzer reran PatternA
on the same ten development questions and used that fresh score for both comparisons.

| Configuration | Answer correctness | Change from fresh PatternA |
| --- | ---: | ---: |
| Fresh PatternA, 3 passages | 0.7654 | — |
| Source-passage repair, 3 passages | 0.7939 | +0.0285 |
| Original retriever, 5 passages | 0.7225 | −0.0429 |

With source-passage repair, two answers improved and eight tied. Only the
AgentOps lab answer used a reconstructed passage. Its score rose from 0.3922
to 0.6275 when the answer included monitoring, tracing, diagnosis and evaluation.
The vLLM answer also gained 0.0500 without a recorded repair. Retrieving five
passages led to three regressions and seven ties.

This run had no holdout. The final task published the original PatternA ZIP
byte-for-byte in its `starter_kit` artifact. The `analysis_report` ZIP contains
`provisional-starter_kit.zip` for inspecting the repair. To evaluate a candidate
for deployment on a new run, set `ANALYZER_VALIDATION_KEY` to a previously
unused benchmark for this corpus in the experiment's test-data bucket.
[Submit an experiment with validation](docs/kfp-experiment-step.md#submit-and-check-one-experiment)

## What happened on the Summit export

Local run `3c0e9be0-6c92-445e-9a2e-f4e0c97c3762` selected **PatternD** with
archived **answer correctness of 0.7703** on ten questions. Here is the
subsequent OpenShell development comparison on those same questions.

| PatternD configuration | Answer correctness | Change from fresh baseline | Context correctness |
| --- | ---: | ---: | ---: |
| Original, 3 passages | 0.7605 | — | 0.9500 |
| 5 passages | 0.7432 | −0.0173 | 0.9500 |
| 10 passages | 0.7375 | −0.0230 | 0.9500 |

The optimizer returned the original starter kit and left the 30-question
validation pool unused. Context correctness measures where the expected
document first appeared. A high score can come from retrieving the right
conference-day file even if the relevant paragraph is missing. The local report is under
`reports/3c0e9be0/cluster-1r4x2grw/tune-gf4x_x7s/`.

The next OpenShell run (`c4ddfffc-faf0-4bd0-8f58-3e2c85253419`) changed
only the system prompt at depth 3. It ran its own baseline because model
outputs vary across calls.

| Ten development questions | Original | Completeness prompt | Paired difference |
| --- | ---: | ---: | ---: |
| Answer correctness (objective) | 0.7655 | 0.7390 | −0.0265 |
| Faithfulness | 0.8177 | 0.7614 | −0.0563 |
| Context correctness | 0.9500 | 0.9500 | 0.0000 |

Three answers improved, three tied and four regressed on the objective. The
bank answer stayed identical at 0.6667. The largest regression was on the vLLM
question (−0.1750). The optimizer kept the original PatternD kit and skipped
validation. The local answers, leaderboard and kit are under
`reports/3c0e9be0/completeness/cluster-w92s9vgu/tune-hy8478dc/`.

### The change that earned a new kit

OpenShell run `afce609e-203a-4650-bcbd-a33666d63d9a` tested a source-passage
retriever with the same model, prompt, depth and Milvus collection as PatternD.
It delivered a changed `starter_kit.zip` after the following paired comparisons.

| Questions | Fresh PatternD | Source passages | Change in answer correctness |
| --- | ---: | ---: | ---: |
| Development (10) | 0.7682 | 0.7918 | +0.0236 |
| Reserved validation (30) | 0.6217 | 0.6404 | +0.0187 |

The AgentOps answer gained the monitoring, tracing, diagnosis and evaluation
objectives from the lab. Its score went from 0.3922 to 0.6275. The other nine
development scores tied. On validation, the SiriusXM answer gained details
about VM optimization, network tuning and quality control, raising its score
from 0.4138 to 0.6429. It also dropped the concrete radio and podcast examples
in the parent's answer. The reconstructed passage reached the reader on this
one validation question. Holding the other 29 scores at their parent values
gives **0.6293** on validation (+0.0076). The full live comparison includes
variation between model calls.

The locally collected kit, leaderboard and per-question results are under
`reports/3c0e9be0/source-passages/cluster-8v_buzq2/tune-wlf9ljp4/`.
The Summit run profile and commands for reproducing the trial are in the
walkthrough. [Run the optimizer](docs/optimize-and-deploy.md#3-run-the-optimizer-on-openshift)

### How the source repair works

The local plan found three retrieved passages ending in a colon on the AgentOps
question. The second matched `#/texts/54` in the May 13 Docling document. Its
next sibling held the lab objectives. The other two continuations described
different sessions, so choosing the passage mattered as much as extending it.

The sandbox builds a lookup from the corpus's Docling files. Each entry holds
a document key, an unambiguous paragraph ending in a colon, its heading and its
immediate continuation. At question time, the retriever searches the existing
Milvus index. It uses the query to score the returned passages and their
headings. If the best match has a missing continuation that fits, the reader
gets the complete passage first. Total passage text per retrieval stays within
the original UTF-8 byte count. Model token counts may vary.

The baseline and candidate each generate fresh answers. The report records
how many questions actually received reconstructed evidence and the objective
delta on those questions. Promotion requires a positive objective delta both
overall and on that subset, on each evaluated split. A winning kit includes
the retrieval adapter and its corpus lookup in the packaged Python source.
Rebuild the returned kit's serving image to deploy the new retriever.

## Research and implementation plan

Choose a trial by checking where a weak answer lost its supporting evidence.
The research guide describes four candidates, the cheapest comparison for each
and how a winner must fit the original starter kit's deployment workflow.
[RAG experiments to try](docs/rag-experiments-to-try.md)

| Order | Experiment and reason | Evidence required |
| --- | --- | --- |
| 1. Answer completeness · measured | The bank answer named the products but omitted how they were used, although the passage explained it. We tested a general instruction asking for supported roles and relationships. | One prompt edit, same model and index. The ten-question comparison above rejected this edit for PatternD. The controlled trial is available for other exports. |
| 2. Passage boundaries · measured | The source-passages trial repairs a matched paragraph using its immediate Docling sibling. The retriever uses the live query and retrieved documents. | PatternD improved on reserved validation questions. PatternA improved on development and still needs a holdout comparison. Test additional structures, such as lists nested inside a Docling group, where saved answers show missing evidence. |
| 3. Metric audit | The Community Day answer named all five requested projects and scored 0.5517. Unitxt token recall also rewards reference commentary. Review low-scoring answers for requested facts and grounding. | Record cases where the lexical score and a review disagree, along with the original objective and the paired scores. |
| 4. Optional arXiv lookup | Add a read-only lookup for the optimizer using a generic method topic and date range. Fetch arXiv metadata outside the sandbox and stage cached paper IDs, versions, dates and abstracts alongside the run. | Exercise connected and cached-only runs. Record which paper motivated a supported trial, keep benchmark text out of queries, and apply the same local scoring and validation rules to the edit. |

Search terms for further reading include **sufficient context**, **adjacent
passage expansion**, **reflective prompt optimization**, **token recall** and
**paired holdout evaluation**. The following papers motivate experiments and
the API manual describes the proposed metadata lookup.
[Tessera (2026), structure-aware evidence delivery at a fixed token budget](https://arxiv.org/abs/2610.37080) ·
[Sufficient Context](https://arxiv.org/abs/2411.06037) ·
[GEPA](https://arxiv.org/abs/2507.19457) ·
[arXiv API manual](https://info.arxiv.org/help/api/user-manual.html)

## Generate a diagnostic report

For a model-written diagnosis of a downloaded export, use the standalone
command below. The KFP task runs `auto-analyzer tune --autonomous` directly
on the experiment artifacts and writes its own trial reports.

```bash
uv sync --locked
cp -n .env.example .env
```

Edit `.env`, then run the mode you need:

```bash
# full single-run report with Ragas diagnostics.
uv run --group ragas auto-analyzer
```

The normal command is intentionally short. Paths and mode flags live in `.env`.
CLI flags are available for one-off overrides, but they are not required for
day-to-day use.

## How a single run works

```text
AutoRAG artifact export
  |
  |  load_bundle
  v
RunFacts
  - candidates and settings
  - exported metrics and ranking
  - benchmark quality audit
  - selected examples
  - execution facts and limitations
  |
  |  optional evaluate_ragas
  v
RunFacts + Ragas diagnostics
  |
  |  prepare_prompt + MaaS chat completion
  v
validated Analysis
  |
  |  render_markdown
  v
reports/<name>/
  facts.json
  report.json
  report.md
```

### Deterministic layer

The deterministic layer:

- reads `pattern.json` and `evaluation_results.json` for each candidate;
- matches evaluation rows to benchmark rows by exact question/reference pairs;
- recomputes aggregate metrics and compares them with exported means;
- identifies the supported objective and ranks candidates;
- audits benchmark size, duplicates, missing references, weak references, and
  uncovered source documents;
- retains source pointers and hashes in `facts.json`.

These facts are the source of truth. The model cannot replace exported scores
or invent references.

### Ragas layer

Ragas evaluates saved answers and retrieved passages. The run's exported
objective determines the ranking.

The mapping from an exported experiment artifact to Ragas is:

```text
experiment artifact X
  rag-templates-optimization/<artifact-id>/rag_patterns/<candidate>/
    evaluation_results.json
      question
      answer
      answer_contexts[].text
  documents-discovery/<artifact-id>/test_data
    correct_answers
      |
      |  _selected_samples() in auto_analyzer/ragas.py
      v
Ragas sample
  user_input           = question
  response             = answer
  retrieved_contexts   = answer_contexts[].text
  reference            = correct_answers joined with " / "
      |
      |  _metric_inputs() + metric.ascore()
      v
RagasMetricResult
  metric, score, reason, example_id, candidate
      |
      |  append_ragas_facts()
      v
RunFacts.ragas
      |
      |  prepare_prompt() + model explanation + render_markdown()
      v
report.md
```

For each selected example, Auto-analyzer passes this saved data to Ragas:

| Ragas input | AutoRAG artifact source |
| --- | --- |
| `user_input` | Benchmark/evaluation question |
| `response` | Answer already generated during the experiment |
| `retrieved_contexts` | Answer contexts saved by the RAG run |
| `reference` | One or more benchmark reference answers joined with `/` |

Ragas then uses the configured MaaS model as an independent judge:

| Metric | Question it answers |
| --- | --- |
| `faithfulness` | Are claims in the saved answer supported by the retrieved passages? |
| `context_recall` | Are reference-answer claims represented in the retrieved passages? |

Ragas returns:

- per-example metric scores and judge reasons;
- candidate/metric summaries;
- selected diagnostics, such as retrieval succeeding while generation is weakly
  supported;
- limitations of the sampled diagnostic.

Those results are appended to `RunFacts`, included in the compact model prompt,
and rendered in `report.md` under **Independent Ragas evaluation**. They remain
separate from exported Unitxt/objective metrics.

### Model explanation layer

The model receives:

- the deterministic fact summary;
- benchmark audit results;
- Ragas results, when enabled;
- at most one complete example with its passages, to keep the request small;
- the strict output schema.

The model returns one strength, one weakness, one next experiment, and at most
two limitations. Invalid JSON, unsupported references, or invalid parameter
propositions trigger one repair request. If the repaired report still fails,
`analysis_error.json` records the validation reason without the raw model output.

## How run comparison works

```text
Baseline artifact export -> RunFacts
Comparison artifact export -> RunFacts
  |
  |  compare_runs
  v
RunComparison
  |
  |  render_comparison_markdown
  v
reports/<comparison-name>/
  baseline-facts.json
  comparison-facts.json
  comparison.json
  report.json
  report.md
```

Comparison is deterministic. It compares common candidates, benchmark overlap,
setting differences, and objective changes. It does not call MaaS or Ragas.

If an unchanged configuration changes score, the report recommends measuring
run-to-run variability before interpreting the change as an improvement.

## Configure `.env`

Shell variables override `.env`.

### Paths and modes

| Variable | Meaning |
| --- | --- |
| `ANALYZER_ARTIFACTS` | Single-run artifact directory |
| `ANALYZER_OUTPUT` | Single-run report directory |
| `ANALYZER_FACTS_ONLY` | `true` writes deterministic facts without MaaS |
| `ANALYZER_RAGAS` | `true` adds Ragas diagnostics |
| `ANALYZER_RAGAS_LIMIT` | Examples per Ragas metric, 1–6 |
| `ANALYZER_COMPARE_RUNS` | `true` switches the default command to comparison |
| `ANALYZER_BASELINE_ARTIFACTS` | Older run for comparison |
| `ANALYZER_COMPARISON_ARTIFACTS` | Newer run for comparison |
| `ANALYZER_COMPARISON_OUTPUT` | Comparison report directory |

### MaaS and model

| Variable | Meaning |
| --- | --- |
| `MAAS_BASE_URL` | Host, `/v1`, or chat-completions URL |
| `MAAS_API_KEY` | Bearer token; omitted from reports and errors |
| `AUTORAG_GENERATION_MODELS` | One model ID, or set `ANALYZER_MODEL` when multiple are exported |
| `ANALYZER_MODEL` | Explicit model for explanation and Ragas judging |
| `SSL_CERT_FILE` | Optional private CA bundle |

### Request limits

| Variable | Default | Meaning |
| --- | ---: | --- |
| `ANALYZER_TIMEOUT_SECONDS` | 120 | Client timeout for main and Ragas requests |
| `ANALYZER_MAX_TOKENS` | 1200 | Main report completion cap |
| `RAGAS_MAX_TOKENS` | 2000 | Ragas judge completion cap |
| `RAGAS_RETRIES` | 3 | Bounded retries for transient Ragas connection errors, 0–5 |
| `ANALYZER_MAX_PROMPT_CHARS` | 32000 | Main prompt budget, including one possible repair |
| `ANALYZER_STREAM` | true | Stream main model output to reduce idle timeout risk |
| `ANALYZER_ENABLE_THINKING` | Qwen3 default false | Explicit model thinking switch |

## Expected artifact layout

```text
<run>/
  rag-templates-optimization/<artifact-id>/rag_patterns/<candidate>/
    pattern.json
    evaluation_results.json
  rag-templates-optimization/<artifact-id>/starter_kit/starter_kit.zip
  documents-discovery/<artifact-id>/test_data
  documents-discovery/<artifact-id>/discovered_documents/documents_descriptor.json
  text-extraction/<artifact-id>/extracted_text/<document-key>.json
  search-space-preparation/<artifact-id>/search_space_report
  <component>/<artifact-id>/component_status/component_status.json
  publish-component-stage-map/<artifact-id>/component_stage_map/component_stage_map.json
```

Artifact and candidate IDs may vary. Only one optimization export is allowed in
a run root. Optional artifacts can be absent; malformed or ambiguous required
data fails explicitly rather than being guessed.

## Output files

Single-run reports contain:

- `facts.json`: deterministic facts, evidence references, and optional Ragas results;
- `report.json`: report envelope, model provenance, and model analysis;
- `report.md`: human-readable report;
- `analysis_error.json`: safe failure reason, written only on failure.

Comparison reports contain:

- `baseline-facts.json` and `comparison-facts.json`;
- `comparison.json`;
- `report.json`;
- `report.md`.

Existing report files in the configured output directory are overwritten.

## Check MaaS access

```bash
uv run auto-analyzer --check-endpoint
```

This sends a tiny chat request using the same `.env`, model, authentication,
TLS, and thinking settings. It sends no experiment data.

To test the full analysis input with a small output cap, first set
`ANALYZER_ARTIFACTS`, then run the same command. A tiny success does not
guarantee that full report generation succeeds.

## Boundaries

- Ragas evaluates saved answers; it does not create new answers.
- Ragas scores are diagnostics, not a replacement for the exported objective.
- The model explains evidence; it does not prove causality.
- Recommendations are limited to supplied candidates, parameters, values, and
  benchmark evidence.
- Benchmark and semantic conclusions still require human review.
- The reporting modes operate on saved predictions. The index POC adds a separate
  replay and holdout workflow for agentic patterns and Summit Markdown.

## Verification

```bash
uv run pytest -q
uv lock --check
```

Tests use synthetic artifact exports and mocked HTTP/Ragas calls. They do not
require credentials or live experiment data.
