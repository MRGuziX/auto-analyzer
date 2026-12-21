# Get a better RAG pattern, deploy it and check it

Start at step 1 for your own AutoRAG export. **If you have the measured Summit result in this workspace, start at step 4** and use its example report directory. That kit has already passed the development and validation comparisons. Experiment exports, reports and cluster profiles live locally and are excluded from Git.

## 1. Prepare the export and validation questions

From the auto-analyzer repository root, use `uv` to install the analyzer (Python 3.13 or newer) and create its configuration on first use.

```bash
uv sync --locked
cp -n .env.example .env
```

Download one completed experiment into a folder such as `experiments_artifacts/succeed/run/`. Preserve the component directories and their artifact IDs. For the OpenShift POC you need a trusted agentic starter kit, a reachable original Milvus collection, MaaS chat and embedding endpoints, and the AI4RAG Unitxt metric bundle.

| Input inside the run | Purpose |
| --- | --- |
| `rag-templates-optimization/*/rag_patterns/*/{pattern.json,evaluation_results.json}` | Rank patterns by the run's objective and inspect each pattern’s saved answers and passages. |
| `rag-templates-optimization/*/starter_kit/starter_kit.zip` | Reproduce the winning agent and build a challenger from it. |
| `documents-discovery/*/test_data` and `discovered_documents/documents_descriptor.json` under the same artifact ID | Match questions, references and original document keys. |
| `text-extraction/*/extracted_text/<document-key>.json` | Build the source-passage lookup from Docling. For this trial the extraction files supply the corpus text. |
| `search-space-preparation/*/search_space_report` and each pattern’s `conversations.json`, when available | Identify supported retrieval depths and inspect follow-up searches. |

For a **validated** kit, prepare a separate JSON array in the same format as `test_data`. Each row needs a question, nonempty `correct_answers`, and `correct_answer_document_keys` from this corpus. Use previously unseen questions and check for paraphrases of the development questions. Auto-analyzer filters duplicates by normalized question text. Without this file, a development winner is provisional.

To see the required fields and how your producer spells a document key, inspect one existing row.

```bash
jq '.[0] | {question, correct_answers, correct_answer_document_keys}' \
  experiments_artifacts/succeed/run/documents-discovery/*/test_data
```

## 2. Configure the run and read the offline plan

Use the kubeconfig context and project you intend to use for this experiment. These commands show their current names.

```bash
oc config current-context
oc project -q
```

Edit the corresponding entries in the repository's `.env`. Replace the example paths and angle-bracket values with your own.

```dotenv
ANALYZER_ARTIFACTS=experiments_artifacts/succeed/run
ANALYZER_OUTPUT=reports/my-optimizer-run
ANALYZER_VALIDATION_BENCHMARK=/path/to/unused-questions.json
CLUSTER_CONTEXT=<context>
CLUSTER_PROJECT=<project>
ANALYZER_SANDBOX_IMAGE=<pullable image built for the original winning kit>
OPENSHELL_GATEWAY_SECRET=optimizer-gateway-client
ANALYZER_MAAS_SECRET=maas
ANALYZER_MILVUS_SECRET=milvus
```

```bash
uv run auto-analyzer tune --plan-only
```

Open the printed `report.md`. Check the selected parent, objective, weak answers and proposed changes. For `source-passages`, look for a passage ending before a useful continuation in the same document. This step runs offline.

## 3. Run the optimizer on OpenShift

Use a project with a data science pipeline server (DSPA), an installed OpenShell gateway and a runtime image the sandbox service account can pull. The **pipeline project** needs a gateway client Secret with `ca.crt`, `tls.crt` and `tls.key`, a MaaS Secret with `MAAS_BASE_URL` and `MAAS_API_KEY`, and a Milvus Secret with `MILVUS_URI` and any token or CA required by the collection. With the project selected, check the names you configured (defaults shown).

```bash
oc get secret optimizer-gateway-client maas milvus -o name
```

**If you need the initial runtime image**, extract the *original* exported kit into a separate working directory. From its `starter_kit/` folder, run `APP_NAME=rag-eval-runtime make build-openshell` with an unused build name. Set `ANALYZER_SANDBOX_IMAGE` to the resulting `Image ready` reference and grant the gateway's sandbox service account pull access in the image project. If the build reports a stale lock, resolve it in this working copy for the kit's Python 3.12 environment. The live evaluator checks that the resulting runtime reproduces the archived scores. [Cluster setup details](../POC-README.md#run-the-optimizer-inside-openshell-on-openshift)

From the **analyzer repository root**, build the launcher once for this code revision, then submit the run.

```bash
uv run --python 3.12 components/optimizer/cluster.py build
uv run --python 3.12 components/optimizer/cluster.py run
```

The autonomous run chooses the parent and tool from the full leaderboard for each of up to five trials. To test only the source repair, add `--trial source-passages` to the **run** command. If you pin `ANALYZER_LAUNCHER_IMAGE`, use the digest of the newly built launcher. The Summit workspace already has a launcher profile.

```bash
uv run --python 3.12 components/optimizer/cluster.py run \
  --env-file reports/3c0e9be0/source-passages/optimizer.env --trial source-passages
```

The command stages the local files, prints a KFP run ID, waits for completion and prints `Results: .../cluster-...`. Open that specific directory's `tune-*` subdirectory. The sandbox first reproduces the archived scores, then evaluates fresh parent and challenger answers on the same questions. Only a development winner advances to validation. If a run fails, the printed PVC name can be passed to `cluster.py collect --claim <claim>` using the same profile to retrieve any partial report.

## 4. Identify exactly what qualified for deployment

For a **new run**, paste the directory printed after `Results:` into `RESULTS_DIR` and select its tuning report.

```bash
RESULTS_DIR='/path/printed/after/Results'
REPORT_DIR=$(dirname "$RESULTS_DIR"/tune-*/report.json)
```

For the **existing Summit kit** in this workspace, use this assignment from the analyzer repository root instead.

```bash
REPORT_DIR=reports/3c0e9be0/source-passages/cluster-8v_buzq2/tune-wlf9ljp4
```

Read the decision and the paired results from that directory.

```bash
REPORT_DIR=$(cd "$REPORT_DIR" && pwd)
jq '{parent: .plan.pattern, objective: .plan.objective, selected, status, kit}' "$REPORT_DIR/report.json"
jq '.plan.objective as $m | .comparisons | to_entries[] |
    {comparison: .key, original: .value.baseline[$m], challenger: .value.candidate[$m],
     delta: .value.delta[$m], wins: .value.wins, ties: .value.ties, losses: .value.losses}' \
    "$REPORT_DIR/report.json"
```

| What the report says | What the user receives |
| --- | --- |
| A challenger is selected and improved on development and separate validation questions | `starter_kit.zip` contains the promoted challenger. Continue to step 5. |
| A challenger is selected with a provisional development gain | `provisional-starter_kit.zip` contains the candidate. Supply a fresh validation pool to establish a validated result. |
| `selected` is `original` | `starter_kit.zip` contains the original winner. Read the paired regressions in `report.md`. |

Use `leaderboard.html` to compare all exported patterns and measured challengers. The first row is the development leader. The `selected` and `kit` fields record the deployment decision. For the Summit case, expect `source-passages`, **0.7682 → 0.7918** on development and **0.6217 → 0.6404** on validation. This query shows the validation answer that actually used the repair.

```bash
jq '.cases[] | select(.source_passages_used > 0) |
    {question, answer, source_passages_used, scores}' "$REPORT_DIR/validation-source-passages.json"
```

That example is the SiriusXM audio workloads question. The baseline answer is in `validation-original.json` under the same question. One of 30 validation questions used the repair. [Interpretation of the measured gain](../README.md#the-change-that-earned-a-new-kit)

## 5. Build and deploy the selected kit alongside the original

Use a deployment shell with `oc` logged in, a gateway-compatible `openshell` executable on `PATH`, Python 3, `make`, `unzip`, `curl` and `jq`. The kit uses the **current `oc` context**. Verify it matches step 2. Its deployment identity needs to manage builds, service accounts and tokens in the app project, read the gateway certificate Secret, create the agent Route in the OpenShell namespace and request the sandbox reviewer token. The bundled `README.md` describes the cluster prerequisites.

Unpack the exact ZIP named in the report into a fresh directory. Keep the extracted kit for later updates or cleanup.

```bash
KIT=$(jq -er '.kit' "$REPORT_DIR/report.json")
unzip -tq "$REPORT_DIR/$KIT"
mkdir "$REPORT_DIR/deployment" && unzip -q "$REPORT_DIR/$KIT" -d "$REPORT_DIR/deployment"
cd "$REPORT_DIR/deployment/starter_kit"
oc config current-context
oc project -q
```

Choose a **new, short app and sandbox name** for this deployment. The deploy helper replaces a sandbox with the chosen name. The example below uses `rag-src-poc`; choose an unused name in your workspace. Confirm the MaaS and Milvus Secret names in the kit's `values.yaml`. Its own `.env`, if present, overrides shell settings.

```bash
export APP_NAMESPACE="$(oc project -q)"
export APP_NAME=rag-src-poc
export OPENSHELL_SANDBOX_NAME="$APP_NAME"
export OPENSHELL_NAMESPACE=openshell
export OPENSHELL_WORKSPACE=default
export OPENSHELL_GATEWAY_NAME=openshift
python3 openshell/cli.py config
```

Check that `image`, `route_name`, `agent_sa_name` and `sandbox_name` resolve to the new deployment. Build from **this directory** with the returned source and dependency lock. For `source-passages`, the adapter and its generated index are installed into the Python package. Copying only `agent_config.json` into an older image would leave the original retrieval code in service.

```bash
make build-openshell
```

After the build reports `Image ready`, pin the new image by digest.

```bash
IMAGE_NAME=$(python3 openshell/cli.py config | jq -er '.image')
IMAGE_DIGEST=$(oc -n "$APP_NAMESPACE" get istag "$IMAGE_NAME:latest" -o jsonpath='{.image.metadata.name}')
export OPENSHELL_IMAGE_REF="image-registry.openshift-image-registry.svc:5000/$APP_NAMESPACE/$IMAGE_NAME@$IMAGE_DIGEST"
python3 openshell/cli.py config
```

Verify that `sandbox_image` now ends in the new `@sha256:…` digest. Deploy from the same shell.

```bash
make deploy-openshell
```

The deploy target refreshes the workstation's gateway registration using `openshell-client-tls` in the gateway namespace, starts the agent and prints its HTTPS URL. The project Secret in step 2 is the pipeline launcher's identity.

## 6. Check the running agent and its answers

From the same kit directory and shell, get the Route from the gateway namespace. For private serving certificates, set `CURL_CA_BUNDLE` to the CA file that signs the Route's serving certificate.

```bash
KIT_CONFIG=$(python3 openshell/cli.py config)
ROUTE_NAME=$(printf '%s' "$KIT_CONFIG" | jq -er '.route_name')
CLIENT_SA=$(printf '%s' "$KIT_CONFIG" | jq -er '.agent_sa_name')
HOST=$(oc -n "$OPENSHELL_NAMESPACE" get route "$ROUTE_NAME" -o jsonpath='{.spec.host}')
curl -fsS "https://$HOST/health" | jq -e '.status == "healthy" and .agent_initialized == true'
```

Expect `true`. For a **source-passages** kit, inspect the retriever imported by the agent code in that sandbox.

```bash
openshell -g "$OPENSHELL_GATEWAY_NAME" sandbox exec "$OPENSHELL_SANDBOX_NAME" --no-tty -- \
  /usr/bin/python3.12 -c '
import sys
sys.path[:0] = [f"/sandbox/.local/{d}/python3.12/site-packages" for d in ("lib", "lib64")]
from agentic_rag.agent import initialize_retriever
from agentic_rag.source_passage_index import INDEX
print(initialize_retriever.__module__, len(INDEX), sum(map(len, INDEX.values())))
'
```

The Summit kit should print `agentic_rag.source_retriever 4 204` (module, documents, continuations). Other corpora have their own counts in `report.json` under `plan.source_index`.

Send a real question with a short-lived token for the **app project's client ServiceAccount**. For your own corpus, substitute a question from a case that improved in step 4.

```bash
CLIENT_TOKEN=$(oc -n "$APP_NAMESPACE" create token "$CLIENT_SA" --duration=10m)
curl -fsS "https://$HOST/v1/responses" \
  -H "Authorization: Bearer $CLIENT_TOKEN" -H 'Content-Type: application/json' \
  -d '{"input":"What is the AgentOps lab about at Red Hat Summit and what will attendees learn?"}' \
  | jq -er '.output_text'
unset CLIENT_TOKEN
```

The measured Summit answer covered monitoring, tracing multi-agent executions, diagnosing distributed failures and evaluating LLMs. Check those facts in the response and compare them with the saved development answers. Wording can vary. The HTTP response shows what the user receives. The paired Unitxt report in step 4 measures quality across the benchmark and records which answers used reconstructed passages.

If health is still initializing, retry it after startup. For a 401, verify the client ServiceAccount and token. The kit's `make rotate-tokens` refreshes its client and reviewer tokens. To retire this deployment, run `make undeploy-openshell` from the same kit with the same app, workspace and sandbox settings.
