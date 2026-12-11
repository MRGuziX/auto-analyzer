# Can we improve the winning RAG pattern?

A user brings a completed AutoRAG run in a local folder such as `experiments_artifacts/succeed/run`. The goal is to return a starter kit they can use on OpenShift, together with evidence that the change helped. The corpus can contain conference sessions, product manuals, or other material. The trials below reuse the winner's existing collection and model. [Measured PatternD result and returned kit location](README.md#the-change-that-earned-a-new-kit)

For commands to run the optimizer, select the validated kit, deploy its image and test the serving endpoint, follow the [step-by-step OpenShift guide](docs/optimize-and-deploy.md).

## Read one failure before changing anything

In run4, Pattern1 won with an overall score of **0.8369**. One question asked which open source projects appeared in the Community Day AI kickoff. The answer listed Linux products from a speaker biography. The reference listed vLLM, PyTorch, llm-d, Kubeflow and KServe. Because the source file contains an entire conference day, retrieving a passage from that day earned full document-level context credit. The answer-correctness score for that question was only **0.3448**.

When you read a weak answer, ask two questions. **Was the needed evidence in the passages the agent saw? Did the answer use it?** The first points toward retrieval. The second points toward generation. A low score alone cannot distinguish them.

## What we take from the local export

| Input | What we do with it |
| --- | --- |
| Each pattern's `pattern.json` | Rank by the marked optimization objective. Pick one winner and record its settings. |
| Winner's `evaluation_results.json` | Read answers, ordered passages, document keys and per-question scores together. |
| Winner's `conversations.json`, when available | Inspect follow-up searches and the evidence that reached the agent. |
| `documents-discovery/*/test_data` | Use the exact questions and references from this run. Only the question goes to the agent. |
| `search_space_report` and `starter_kit.zip` | Find a supported alternative retrieval depth and the runnable config for the winning pattern. |

## What changes in the starter kit

Each trial starts from the original `agent_config.json`. The report records the field, old value, proposed value, and the cases that motivated it.

| Trial | One change | Why test it? |
| --- | --- | --- |
| Retrieve more evidence | Change `retrieval.number_of_chunks`. For run4 the winner uses five and the exported search space also allows ten. | Useful evidence may sit below the retrieval cutoff. More passages also consume context and may introduce distractions. |
| Cover missing details | Append an instruction to `prompts.system_message` asking the agent to answer each part, preserve supported names and quantities, and identify missing evidence. | A response may leave out a requested fact even though the retrieved text contains it. The original prompt and language instructions still apply. |
| Complete a source passage | Bundle the source lookup and change the Python retriever used by the agent. Restore a matched paragraph's continuation within the original text byte count. | The correct document may rank highly while the passage ends before the requested details. |

Run the original and applicable variants on the same questions against the same model and collection. Capture fresh answers **and** the passages each received. Select on the development questions. If a separate benchmark is available, compare the selected variant and original once on those fresh questions. A development-only gain is provisional. If the candidate fails to improve, keep the original kit.

The earlier Summit experiment used a session-specific index and an extractive reader. Its **0.8697** development score belongs to that experiment. Retrieval-depth and prompt changes need their own measurements. [Earlier experiment](docs/index-improvement.md)

## Run it

Copy `.env.example` to `.env` on first setup. Set `ANALYZER_ARTIFACTS` to the downloaded run directory and `ANALYZER_OUTPUT` to the parent directory for reports. The optional `ANALYZER_VALIDATION_BENCHMARK` points to a local JSON file in the same format as `test_data`. The command filters repeated questions by normalized text. Check for semantic paraphrases when assembling your pool.

```bash
uv run auto-analyzer tune --plan-only
uv run auto-analyzer tune
uv run auto-analyzer tune --autonomous
```

For a single controlled comparison, use `uv run auto-analyzer tune --trial answer-completeness`.
Add `--plan-only` to read the exact proposed prompt offline. On OpenShift,
pass `--trial answer-completeness` to `components/optimizer/cluster.py run`
after building the updated launcher. The trial appends one general instruction
about requested roles and relationships and reuses the winning retrieval configuration.

The offline plan also checks the saved weak cases for passages ending in a
colon. If the export contains `text-extraction/*/extracted_text/<document-key>.json`,
it looks for a unique matching final paragraph and inspects its next Docling
text sibling in reading order. The JSON report includes document keys, hashes,
block references and previews for review. Missing, ambiguous, unsupported or
oversized extractions (over 32 MiB per file) are counted as unavailable.
For a live comparison, run `uv run auto-analyzer tune --trial source-passages`
locally or pass `--trial source-passages` to `components/optimizer/cluster.py run`.
The candidate uses the original collection and an additional source lookup
packaged inside the starter kit. On a matching live query it restores the
continuation before the LLM receives its passages. The default optimizer
tries this repair first when the local evidence identifies a recoverable split
and the exported retriever supports the adapter. The report shows the number
of questions on which reconstructed evidence actually reached the reader.

The first command works offline. The second runs the **trusted exported starter kit's Python code** against its existing collection. Run it where both MaaS and the vector store are reachable. For run4, set `MAAS_BASE_URL`, `MAAS_API_KEY`, `MILVUS_URI` and the appropriate Milvus authentication and CA settings. Use credentials with read access to the existing collection. The evaluator asks the agent for the passages used via `generate(question)`.

This first version accepts completed agentic runs with the three Unitxt metrics listed below and their AI4RAG overall score. It uses the run's marked objective for selection. A run with a different evaluator needs an adapter for that evaluator before its scores can be compared.

By default, uv prepares the kit's declared Python dependencies in a temporary environment and the evaluator checks that they reproduce the archived scores. For an already provisioned runtime, set `ANALYZER_RUNTIME_PYTHON` to that Python executable. In that case, align the deployment dependencies with the runtime versions listed in the results. The run4 kit's original lock records AI4RAG 0.18.0 while its project declares >=0.25.4.

Each invocation prints a new report path. `report.md` explains the changes and comparisons. `report.json` includes exact config values, selection evidence and paired deltas. Each evaluated arm also saves its answers, retrieved passages, references and metric scores. A development-only winner produces `provisional-starter_kit.zip`. A validated winner produces `starter_kit.zip`; when the original wins, this file contains the original kit. The default runtime includes its resolved lock in a changed kit. Use the selected kit's tested dependency versions when deploying.

For the optional Ragas and model-written diagnosis, run `uv run --group ragas auto-analyzer --no-compare-runs --ragas --no-facts-only` on the same export with your MaaS settings. The tuning report uses the full paired Unitxt evaluation to select the returned kit.

## Run the optimizer inside OpenShell on OpenShift

The Kubeflow component creates one sandbox per invocation. A recoverable source split gets the first trial when the kit supports the source-passage adapter. For other decisions, the optimizer calls the MaaS chat model with aggregate scores, weak-case counts, allowed retrieval depths and the current system prompt. It can change the retrieval depth, append a general instruction, or stop. Each candidate starts from the original winner. The second decision sees the first trial's metric changes and counts of improved, tied and regressed answers. The exported kit's RAG agent handles the benchmark questions. AI4RAG and Unitxt score its answers and passages. All candidates reuse the original Milvus collection.

For this POC, use a trusted agentic starter kit with a live Milvus collection, MaaS generation and embedding models, and the Unitxt metric bundle above. The launcher image runs the OpenShell CLI. The sandbox image runs the kit's Python 3.12 dependencies, the bundled Milvus proxy and the optimizer. To prepare the sandbox image, use the winning kit's `make build-openshell` in the target project. Its build prints the resulting image reference. The OpenShell runtime service account needs pull access to that image. Use a runtime built for the supplied kit. Check the kit's dependency lock if its image build reports a stale lock.

Set these values in the repository's `.env`. Obtain the gateway identity from the operator managing your OpenShell gateway. The named Secret must exist in the pipeline project and contain `ca.crt`, `tls.crt` and `tls.key`. The project MaaS and Milvus Secrets default to `maas` and `milvus`.

The producer's setup script installs the shared gateway. Its final connectivity check uses the installer’s logged-in `oc` identity to read `openshell-client-tls` in the gateway namespace and register the CLI on that machine. The optimizer's KFP launcher runs with the pipeline service account. Its Secret volume resolves in the pipeline project. You can reuse the installed gateway and route across runs. [Gateway setup script](https://github.com/MRGuziX/pipelines-components/blob/main/scripts/setup-openshell-gateway.sh#L278-L299)

```dotenv
CLUSTER_CONTEXT=<context from oc config get-contexts>
CLUSTER_PROJECT=<pipeline project>
OPENSHELL_GATEWAY=https://<OpenShell gateway route>
OPENSHELL_GATEWAY_SECRET=<project Secret for the gateway client>
ANALYZER_SANDBOX_IMAGE=<pullable winning starter-kit runtime image>
ANALYZER_ARTIFACTS=experiments_artifacts/succeed/run4
ANALYZER_OUTPUT=reports/optimizer
# Optional independent validation pool
# ANALYZER_VALIDATION_BENCHMARK=data/rh_summit/benchmark_data_hermetic.json
```

From the repository root, with `oc` logged in, build the launcher once per code revision, then submit an experiment. The script uses the specified kubeconfig context for its OpenShift commands.

```bash
uv run --python 3.12 components/optimizer/cluster.py build
uv run --python 3.12 components/optimizer/cluster.py run
```

The submitter selects the winner and stages the scoring artifacts, its starter kit and optional validation file on a temporary project PVC. It submits the pipeline to the project's DSPA and prints the PVC and KFP run IDs. The component uploads the inputs to its sandbox, runs the optimizer there, downloads a results archive to the PVC and deletes the sandbox. The submitter retrieves those results into a new local report directory and removes the PVC after successful collection. A failed KFP run retains the claim for inspection. If the component produced a partial report, retrieve it with `uv run --python 3.12 components/optimizer/cluster.py collect --claim <printed-claim>`. The recovery command leaves the claim available for manual cleanup.

Open **leaderboard.html** to see each exported pattern and each measured challenger on the development questions. The fresh parent score and paired deltas show whether the edit helped under current serving conditions. **report.md** explains the changes and links the returned kit. **leaderboard.json** keeps validation comparisons separate. A challenger can rank first on development and still lose to the original on validation. Model output can vary between calls. A single paired run measures the observed change on those questions.

To inspect the compiled pipeline offline, run `uv run --python 3.12 components/optimizer/cluster.py compile --output /tmp/optimizer.yaml`. Search terms for this part of the POC include `Kubeflow Pipelines container component`, `OpenShell sandbox policy`, `Milvus collection`, and `paired holdout evaluation`.

## Learn the metrics used in run4

| Metric | How to read it | Search terms |
| --- | --- | --- |
| Unitxt answer correctness | Fraction of normalized reference tokens covered by the answer, taking the best matching reference. Paraphrases can receive less credit. | `Unitxt external_rag answer_correctness token overlap recall` |
| Unitxt faithfulness | Fraction of answer tokens supported by the best matching retrieved passage. Copying an irrelevant passage can score highly. | `Unitxt TokenOverlap precision RAG faithfulness` |
| Unitxt context correctness | Reciprocal rank of the first retrieved document with an expected source key. Rank 1 scores 1, rank 3 scores ⅓, and a miss scores 0. The mean across questions is MRR. | `mean reciprocal rank MRR document retrieval`, `passage relevance vs document relevance` |
| AI4RAG overall score | Arithmetic mean of the component scores. Check each component and the per-question regressions as well as the average. | `AI4RAG calculate_overall_score`, `macro average evaluation metrics` |
| Ragas faithfulness and context recall | The optional diagnostic uses a model to assess claim support and how much of the reference can be attributed to the retrieved context. These have their own evaluator and scale interpretation. | `Ragas faithfulness claims`, `Ragas LLMContextRecall`, `LLM as a judge` |

The producer's mapping identifies the exact Unitxt catalog metrics. Their definitions reveal what a score actually rewards. [AI4RAG evaluator](https://github.com/IBM/ai4rag/blob/dc1b096e138bfe66012c9dd6f4566ed386633bb9/ai4rag/evaluator/unitxt_evaluator.py) · [Unitxt RAG catalog](https://github.com/IBM/unitxt/tree/main/src/unitxt/catalog/metrics/rag/external_rag) · [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)

## A short learning session

1. Pick one question in the winner's `evaluation_results.json`. Hide the scores. Read the reference, answer and first three passages. Write down one missing fact and where you expected to find it.
2. Reveal the scores. Work out the reciprocal rank by hand using the gold document keys in `test_data`. Could the right document still contain the wrong passage?
3. Choose one trial and predict which metric should move. After evaluation, read one improved answer and one regression. Search for `retrieval top-k recall vs precision`, `paired evaluation`, `ablation study`, and `holdout set selection bias`.

To find the worked example locally, run this from the repository root. Remove the final projection to see the retrieved passages and source keys too.

```bash
jq '.[] | select(.question | contains("Community Day")) | {question, answer, correct_answers, metrics}' \
  experiments_artifacts/succeed/run4/rag-templates-optimization/*/rag_patterns/Pattern1/evaluation_results.json
```
