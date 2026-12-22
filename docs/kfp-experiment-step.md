# Run the analyzer as the final AutoRAG step

The optional **Analyze Experiment** task runs after RAG templates optimization for MaaS/Milvus experiments using the `speed` preset. Select a pipeline version containing this task and set `analyze_experiment=true`. The `autox-ci` equivalent is `ANALIZE_EXPERIMENT=True`. With the flag unset or false, CI omits the parameter, including when submitting to an older pipeline.

**Already ran it successfully on this cluster?** Use the configured project and submit another experiment. KFP creates a fresh sandbox for each analyzer invocation. The gateway, service-account pull-secret links and project configuration persist between runs. [Submit and check one experiment](#submit-and-check-one-experiment)

## Configure the project once

1. Use the launcher already pinned by the pipeline. If publishing a new launcher, build it from the **auto-analyzer** checkout using the producer's AutoRAG training image as its base. To publish the Linux AMD64 image to the POC Quay repository, use Docker.

   ```bash
   docker build --platform=linux/amd64 -f components/optimizer/Containerfile \
     --build-arg BASE_IMAGE=quay.io/opendatahub/odh-autorag:odh-stable \
     -t quay.io/tguzik/auto-analyzer:kfp-poc .
   docker push quay.io/tguzik/auto-analyzer:kfp-poc
   ```

   For an OpenShift binary build, set `ANALYZER_KFP_BASE_IMAGE`, `CLUSTER_PROJECT` and `CLUSTER_CONTEXT` in the local `.env` and run the following command. It publishes to the project's internal registry.

   ```bash
   uv run --python 3.12 components/optimizer/cluster.py build
   ```

2. In the experiment's OpenShift project, configure the gateway endpoint and the sandbox runtime image. The runtime is built from a compatible agentic starter kit and contains the AI4RAG evaluators used by the producer. The KFP launcher mounts the project Secret `optimizer-gateway-client` (`ca.crt`, `tls.crt`, `tls.key`) to authenticate to the gateway. It uses the experiment's MaaS and database Secrets for model and Milvus access and receives the sampled benchmark through the upstream artifact. The sandbox service account needs pull access to the kit runtime image in the project that owns it. [OpenShell setup and runtime build](optimize-and-deploy.md#3-run-the-optimizer-on-openshift)

   ```bash
   oc create configmap auto-analyzer-config \
     --from-literal=OPENSHELL_GATEWAY=https://YOUR-GATEWAY \
     --from-literal=ANALYZER_SANDBOX_IMAGE=YOUR-PULLABLE-RUNTIME-IMAGE \
     --dry-run=client -o yaml | oc apply -f -
   ```

3. If using a local pipeline package, compile it from the **pipelines-components** checkout. The component takes its launcher image from `AUTO_ANALYZER_IMAGE` in `utils/consts.py`. When publishing a different launcher, update that digest and the matching entry in `scripts/validate_base_images/base_image_allowlist.yaml` before compiling. The example writes a separate YAML for testing.

   ```bash
   uv run python - <<'PY'
   from kfp.compiler import Compiler
   from kfp_components.pipelines.training.autorag.documents_rag_optimization_pipeline.pipeline import (
       documents_rag_optimization_pipeline,
   )
   Compiler().compile(documents_rag_optimization_pipeline, "autorag-with-analyzer.yaml")
   PY
   ```

### Controller and router image pulls

On the Summit cluster, the first `analyze_experiment` attempt reached the gateway and failed during sandbox creation with `timed out waiting for gated workload Pod`. The retry succeeded after linking the existing registry secret to both service accounts in `agent-sandbox-system` and restarting the deployments. For an installation using that namespace and secret, these were the one-time setup commands.

```bash
oc -n agent-sandbox-system secrets link agent-sandbox-controller pull-secret-brew --for=pull
oc -n agent-sandbox-system secrets link default pull-secret-brew --for=pull
oc -n agent-sandbox-system rollout restart deployment/agent-sandbox-controller deployment/sandbox-router-deployment
oc -n agent-sandbox-system rollout status deployment/agent-sandbox-controller --timeout=5m
oc -n agent-sandbox-system rollout status deployment/sandbox-router-deployment --timeout=5m
```

The links persist on the service accounts. Once both deployments have rolled out, retry the failed task or submit the next experiment directly. Recheck the links if you move to another cluster or controller namespace, or if the service accounts are recreated. For a private OpenShift runtime image in another project, grant the sandbox workload's service account `system:image-puller` in the image project. On the Summit installation this identity was `system:serviceaccount:openshell:openshell-sandbox`.

## Submit and check one experiment

In **autox-ci**, set these entries in `autox_tests/.env.rag` alongside your existing functional test settings. For a managed pipeline, select a registered version containing the new step. For a local package, use the following settings.

```dotenv
RHOAI_USE_MANAGED_PIPELINES=false
AUTORAG_PIPELINE_PATH=/path/to/autorag-with-analyzer.yaml
ANALIZE_EXPERIMENT=True
```

```bash
./run_tests.sh --suite autorag --env-file autox_tests/.env.rag \
  -t smoke,answer_correctness "autorag and positive and not indexing"
```

With analysis enabled, supported runs show two nodes after **Build leaderboard**. Select a node and choose **View report**. For an unsupported model mode, provider or preset, the stage map records `analysis_skipped_reason`.

| Dashboard node | Work and report |
| --- | --- |
| **Auto-analysis** (`auto_analysis`) | The launcher packages the full experiment leaderboard and judges one weak saved answer per scorable pattern. The OpenShell agent uses the Ragas findings and leaderboard to choose up to five trials. Open `auto_analysis_html/auto-analysis.html` for the original scores, strengths, weak evidence and proposed experiments. |
| **Post-analysis report** (`post_analysis_report`) | The launcher publishes the deployable kit and `post_analysis_html/post-analysis.html`. The report charts each measured gain or loss against its actual parent, explains each tool choice, and identifies the kit returned. Expand a comparison to see the question count and individual metrics. |

The HTML reports are self-contained. Download either file from the KFP task artifacts to share it. A diagnosis describes selected weak answers. Trial scores cover the experiment benchmark, and finalist confirmation repeats generation on those same questions.

Runs created with an earlier pipeline definition have the trial history in the `analysis_report` ZIP under `tune-*/report.md`.

For the diagnosis used to choose those trials, open `tune-*/diagnosis/ragas-report.md` in
`analysis_report`. The launcher uses the existing MaaS connection and defaults to the experiment
winner’s generation model for judging. Its image carries the pinned Ragas dependencies.
The analyzer pod needs HTTPS access to the MaaS endpoint before it starts the sandbox.
If the explanation call fails after scoring, the report retains the measurements and the agent uses them.
If Ragas cannot produce any usable scores, the launcher reports the failure before creating a sandbox.

For deployment, use the **final task's** `starter_kit/starter_kit.zip`. The best eligible development candidate must beat fresh runs of its own parent and the original leaderboard winner in a fresh replay on the same experiment benchmark. Any secondary metric chosen by the agent must hold steady or improve against its parent on both passes. Source repair must also improve the questions that used repaired passages on average. The original kit ships if no challenger qualifies. [Build, deploy and check the selected kit](optimize-and-deploy.md#5-build-and-deploy-the-selected-kit-alongside-the-original)

In the December 14 Summit retry, the sandbox pulled both images, loaded policy version 2 and ran the evaluation. The final task completed `publish_results` and published the original PatternA kit. The source-passage candidate led on development, and that version required a separate holdout for promotion. [PatternA scores and output artifacts](../README.md#summit-kfp-run-with-patterna)

### Upgraded patterns in Results

When the analyzer promotes a challenger, the main **Results** leaderboard adds a row named after its parent, such as `PatternA (upgraded)`. The original rows use their saved experiment scores. The upgrade uses its measured development score for the same objective. Its rank can be below the original winner when the fresh baseline differs from the saved score.

For paired development and validation scores, open **Post-analysis report → View report** or the trial report in the `analysis_report` artifact.

Select **Try this pattern** on the upgraded row to open the usual AutoRAG playground with the evaluated change. Prompt and retrieval-depth trials use the settings saved in the promoted kit. Source-passage repair also uses the kit's document and passage lookup, published as `component_status/source_passages.json`. **Download starter kit** retrieves the analyzer's deployable ZIP. Earlier runs and runs with a provisional or rejected challenger keep their experiment leaderboard.

Register the recompiled pipeline and roll out the matching `odh-dashboard/packages/autorag` frontend and BFF before testing a new run. Build the launcher with the updated optimizer, set its image reference in `utils/consts.py` in pipelines-components, then compile the YAML for registration. The existing compatible starter-kit sandbox runtime supplies the evaluator.
