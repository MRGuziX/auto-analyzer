# Auto-analyzer POC

A standalone CLI that reads local AutoRAG experiment artifacts and reports what
worked, what needs attention, and what experiment to try next. It computes the
numbers in Python and optionally uses a MaaS generation model for the explanation.

It reads saved files without importing sibling repositories or contacting KFP,
S3, or the experiment's vector store. Ragas is available as an optional
diagnostic dependency; automatic tuning remains outside this version.

## Setup

Use Python 3.13 or newer and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
cp .env.example .env
```

Edit `.env`:

```dotenv
ANALYZER_ARTIFACTS=experiments_artifacts/succeed/run2
ANALYZER_OUTPUT=reports/run2a-analysis
ANALYZER_FACTS_ONLY=false
ANALYZER_RAGAS=false
ANALYZER_RAGAS_LIMIT=6
MAAS_BASE_URL=https://your-maas-host/v1
MAAS_API_KEY=your-key
AUTORAG_GENERATION_MODELS="publishers/ai-eng-cracow/models/qwen3-8b-fp8-dynamic"
```

The CLI automatically reads `.env` in the current directory. Shell variables take
precedence. Use `--env-file /path/to/settings.env` to select another file. Values
are read literally; dotenv variable interpolation is disabled. `.env` and reports
are Git-ignored.

`ANALYZER_ARTIFACTS` and `ANALYZER_OUTPUT` provide default input/output paths.
Relative paths are resolved from the directory where you run the command. The
`--artifacts` and `--output` flags override them.

`ANALYZER_FACTS_ONLY` controls whether the command generates deterministic
evidence without contacting MaaS. `ANALYZER_RAGAS` controls whether independent
Ragas diagnostics are added. `ANALYZER_RAGAS_LIMIT` controls how many selected
examples each Ragas metric evaluates. The long CLI flags below override these
values for one invocation.

`ANALYZER_COMPARE_RUNS` switches the default command into deterministic two-run
comparison mode. `ANALYZER_BASELINE_ARTIFACTS` and
`ANALYZER_COMPARISON_ARTIFACTS` identify the older and newer exports;
`ANALYZER_COMPARISON_OUTPUT` is the report directory. Comparison never calls
MaaS or Ragas.

`MAAS_BASE_URL` may end at the host, `/v1`, or `/v1/chat/completions`. A proxy prefix
is retained. The client sends a streaming chat-completions request with bearer
authentication when a key is supplied. API keys are not included in reports or
error messages.

`AUTORAG_GENERATION_MODELS` selects the model that writes the report. Use a single
model ID, or set `ANALYZER_MODEL` explicitly when the generation setting is a
comma-separated list. Model access and JSON response quality depend on your
endpoint. The configured model does not replace model identities in saved results.

For private HTTPS certificates, set `SSL_CERT_FILE` to your CA bundle. Optional
limits in `.env.example` control request timeout, completion tokens, and prompt
characters. `RAGAS_RETRIES` controls bounded retries for transient Ragas judge
connection failures (0-5; the OpenAI client uses short backoff between attempts).
Qwen3 model IDs default to
`chat_template_kwargs.enable_thinking=false` to avoid spending the report budget
on hidden reasoning. Set `ANALYZER_ENABLE_THINKING=true` to enable it explicitly.
Other models omit this option unless configured. This uses the
[Qwen/vLLM thinking switch](https://qwen.readthedocs.io/en/latest/deployment/vllm.html#thinking-non-thinking-modes);
the endpoint must support that parameter.

Streaming is enabled by default, including for existing `.env` files. The client
assembles the response before validating and writing a report. Set
`ANALYZER_STREAM=false` for an endpoint requiring a buffered JSON response.
An endpoint that returns ordinary JSON despite the streaming flag is also supported.

## Check endpoint access

If a model request fails, test the configured endpoint with one tiny chat request:

```bash
uv run auto-analyzer --check-endpoint
```

This reads the same `.env`, model ID, authentication, TLS, and thinking settings
as analysis, caps completion at 32 tokens, and sends no experiment data. It writes
no report and does not retry. Success confirms a tiny chat response; it does not
validate a full analysis report. A truncated reasoning response can still confirm
endpoint reachability.

To test the **actual analysis input** with the same small completion cap:

```bash
uv run auto-analyzer --check-endpoint --artifacts experiments_artifacts/succeed/run1
```

This sends the same prompt/evidence as analysis, allows a truncated response, and
writes no report. If tiny chat succeeds but this fails, the larger input triggers
the problem even with a small output cap. If this succeeds but report generation
fails, investigate longer generation, the combined input/output context budget,
and server/gateway limits. Success does not validate report quality or identify a
root cause.

HTTP errors include elapsed time, status-specific guidance, and a request ID when
available. Raw response bodies and credentials are omitted. A 502 means the gateway
received an invalid upstream response; inspect model readiness and gateway routing.
If the tiny request also fails, diagnose endpoint access before retrying analysis.
If it succeeds but analysis fails, investigate the larger request, generation
latency, context/output limits, and gateway timeout using its request ID.

A long buffered response may exceed a gateway's idle timeout even when a tiny
request succeeds. Streaming can help when tokens arrive before that timeout;
it cannot override a gateway's absolute request deadline or solve a slow first
token. Increasing `ANALYZER_TIMEOUT_SECONDS` alone does not change the gateway's
limit. The client rejects an interrupted stream, even if it contains a parseable
partial JSON report. It requires a finish reason and the final `[DONE]` event.
The HTTPX timeout bounds individual network waits; the stream also checks elapsed
time while receiving lines to stop a continuously active response exceeding the
configured duration.

For MaaS deployments supporting body-based routing, the model ID belongs in the
request body and the endpoint is `/v1/chat/completions`. This requires the gateway's
Inference Payload Processing component. Other deployments may need the model's
published inference URL; use that URL instead of guessing a path. See the
[MaaS inference guide](https://opendatahub-io.github.io/models-as-a-service/dev/user-guide/inference/).

## Analyze the supplied run

Configuration and CLI flags:

| Setting or flag | Description |
| --- | --- |
| `ANALYZER_ARTIFACTS` / `--artifacts` | Input directory containing one exported AutoRAG run. |
| `ANALYZER_OUTPUT` / `--output` | Output directory for `facts.json`, `report.json`, and `report.md`. |
| `ANALYZER_FACTS_ONLY` | Set `true` to generate deterministic facts without calling MaaS. |
| `--facts-only`, `--no-facts-only` | Override `ANALYZER_FACTS_ONLY` for one invocation. |
| `ANALYZER_RAGAS` | Set `true` to add independent Ragas diagnostics. |
| `--ragas`, `--no-ragas` | Override `ANALYZER_RAGAS` for one invocation. |
| `ANALYZER_RAGAS_LIMIT` / `--ragas-limit` | Number of selected examples for Ragas, from 1 to 6. |
| `ANALYZER_COMPARE_RUNS` / `--compare-runs` | Set `true` to compare two saved runs without model access. |
| `ANALYZER_BASELINE_ARTIFACTS` / `--baseline-artifacts` | Baseline run directory for two-run comparison. |
| `ANALYZER_COMPARISON_ARTIFACTS` / `--comparison-artifacts` | Later run directory for two-run comparison. |
| `ANALYZER_COMPARISON_OUTPUT` / `--comparison-output` | Output directory for comparison files. |
| `--check-endpoint` | Send a tiny MaaS chat request; add `--artifacts` to test the full input. |
| `--env-file` | Use a specific dotenv file instead of `./.env`. |

First generate a baseline without an endpoint or credentials:

Set in `.env`:

```dotenv
ANALYZER_FACTS_ONLY=true
ANALYZER_RAGAS=false
```

```bash
uv run auto-analyzer
```

Then generate the explanation using `.env`:

Set:

```dotenv
ANALYZER_FACTS_ONLY=false
ANALYZER_RAGAS=false
```

```bash
uv run auto-analyzer
```

### Compare two saved runs

Configure:

```dotenv
ANALYZER_COMPARE_RUNS=false
ANALYZER_BASELINE_ARTIFACTS=experiments_artifacts/succeed/run1
ANALYZER_COMPARISON_ARTIFACTS=experiments_artifacts/succeed/run2
ANALYZER_COMPARISON_OUTPUT=reports/run1-run2-comparison
```

Run:

```bash
uv run auto-analyzer --compare-runs
```

The comparison answers, with no model request:

- which candidates and metrics improved or regressed;
- which exported settings and benchmark question/reference pairs changed;
- whether the benchmark is too small or incompletely covered to trust the delta;
- what to change next in the benchmark, experiment settings, evaluation, or evidence export.

Comparison is observational. Changed settings alongside changed scores do not
prove causation. A better score does not prove a better pattern until the same
benchmark and configuration are repeated and validated on untouched evaluation
data.

It writes `baseline-facts.json`, `comparison-facts.json`, `comparison.json`,
`report.json`, and `report.md`, replacing those generated files if the output
directory already exists.

### Optional Ragas diagnostics

Install the optional midstream Ragas dependency:

```bash
uv sync --locked --group ragas
```

Then add independent diagnostics for selected examples:

Set:

```dotenv
ANALYZER_FACTS_ONLY=false
ANALYZER_RAGAS=true
ANALYZER_RAGAS_LIMIT=6
```

```bash
uv run --group ragas auto-analyzer
```

This uses the pinned `opendatahub-io/ragas` midstream commit, the configured MaaS
chat model, and the same TLS/API-key settings. It evaluates `faithfulness` and
`context_recall` on selected examples, bounded by `ANALYZER_RAGAS_LIMIT`. Ragas may make
multiple model calls per metric/example. Results are recorded separately and do
not replace the exported Unitxt objective or change candidate ranking.

The CLI can reuse an existing output directory: it replaces the generated
`facts.json`, `report.json`, `report.md`, and `analysis_error.json` files. It
still refuses to write inside the input bundle. Point `--artifacts` at another
individual run directory to compare behavior across runs.

Output files:

| File | Contents |
| --- | --- |
| `facts.json` | Candidate settings, objective ranking, aggregate checks, selected answers/passages, limitations, artifact hashes, and JSON pointers. |
| `report.json` | Mode, validated explanation, proposed experiments, model/prompt provenance, request count, and token use when returned. |
| `report.json` (`ragas`) | Optional independent Ragas metric results and provenance when `--ragas` is used. |
| `report.md` | Human-readable candidate comparison, explanation, next experiments, and evidence links. |
| `analysis_error.json` | Written on failure, with a nonzero exit code. Facts are retained when available; no success report is written. |

The analyzer makes one model request, allowing one additional request to repair
invalid structured output. Network/HTTP failures are explicit; they are not
silently retried or treated as successful analysis. Prompt selection is bounded;
omitted example IDs are recorded in model provenance. The model receives at most
one complete example; the deterministic report retains up to six
selected examples. Repeated passages and shared candidate settings are included
only once. Aggregate checks use a compact table with all original fact IDs and
measurements; full evidence and source pointers remain in `facts.json`. The model
is asked for one strength, one weakness, and one next experiment.

The deterministic report also profiles benchmark quality. It reports question
counts, duplicate questions/pairs, missing reference answers or gold document
keys, repeated references, and how many discovered source documents are covered
by benchmark gold keys. When the benchmark is small or incomplete, the model is
instructed to recommend improving the benchmark before parameter tuning.

## Supported evidence and limits

The reader expects this export layout, with arbitrary artifact and candidate IDs:

```text
<run>/
  rag-templates-optimization/<artifact-id>/rag_patterns/<candidate>/
    pattern.json
    evaluation_results.json
  documents-discovery/<artifact-id>/test_data                 # optional JSON
  search-space-preparation/<artifact-id>/search_space_report  # optional JSON
  <component>/<artifact-id>/component_status/component_status.json
  publish-component-stage-map/<artifact-id>/component_stage_map/component_stage_map.json
```

Only one optimization export per run root is supported. Incomplete candidate
directories are explicitly omitted. A run with component status but no complete
candidates can still produce an execution-focused report. An empty directory is
an invalid input, not evidence that a run failed. Malformed inputs fail explicitly.

Candidate exports must consistently mark one supported maximization objective.
The supported names are `answer_correctness`, `faithfulness`, `context_correctness`,
`overall_score`, `answer_relevancy`, `answer_relevance`, `context_precision`, and
`context_recall`; evaluator identity is also preserved. Unknown objectives fail
instead of guessing score direction. Missing or inconsistent objective measurements
exclude a candidate from ranking.

Examples match within a bundle by unique exact question/reference tuples, with
source-derived IDs. Ambiguous or unmatched records are reported; question text
alone is never used for a join. Parameter proposals are limited to chunk size,
overlap, and retrieval count, with values checked against the saved search space.

Metric names alone do not establish their implementation. The prompt includes
the interpretation limits found in the reviewed development sample. Semantic
judgments and recommendations still need human review. This POC does not prove
causes, statistically significant candidate advantages, or improvement from a
proposed experiment. Recorded duration is not per-question production latency.

## Verification and next steps

```bash
uv run pytest -q
```

Tests use small synthetic exports and mocked HTTP responses. They do not require
credentials or the Git-ignored experiment data. The facts-only path has also been
run on the supplied four-candidate, 44-answer bundle. A live tiny chat request has
succeeded with the configured MaaS model. Full buffered analysis returned HTTP 502
after about 45 seconds, and a streaming request also failed after about 47 seconds.
The prompt has since been compacted and Qwen3 thinking disabled by default. These
changes need live verification, followed by review of the generated explanation;
the cause of the gateway responses remains unconfirmed.

The three runtime dependencies are Pydantic (contracts), HTTPX (MaaS requests), and
python-dotenv (the requested `.env` workflow). pytest is a development dependency.
Versions and transitive dependencies are recorded in `uv.lock`.

See the [POC plan](docs/MINIMAL_POC_PLAN.md), [artifact review](docs/RUN1_ARTIFACT_REVIEW.md),
and [research](RESEARCH.md) for design context.
