"""Run with python -m auto_analyzer from this repository."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from . import __version__
from .artifacts import ArtifactError, load_bundle
from .compare import compare_runs
from .config import (
    ConfigurationError, load_analysis_options, load_comparison_options, load_paths,
    load_settings,
)
from .diagnostics import compute_facts
from .llm import LLMError, check_endpoint, explain
from .ragas import RagasError, append_ragas_facts, evaluate_ragas
from .report import ReportError, render_comparison_markdown, render_markdown


def _write(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["tune"]:
        from .tune import main as tune_main
        return tune_main(argv[1:])
    if argv[:1] == ["improve"]:
        from .improve import main as improve_main
        return improve_main(argv[1:])
    if argv[:1] == ["holdout"]:
        from .holdout import main as holdout_main
        return holdout_main(argv[1:])
    parser = argparse.ArgumentParser(description="Explain a local AutoRAG artifact export.",
                                     epilog="Run auto-analyzer tune --help to test changes on the winning pattern.")
    parser.add_argument("--artifacts", type=Path,
                        help="Directory containing one exported AutoRAG run; defaults to ANALYZER_ARTIFACTS")
    parser.add_argument("--output", type=Path,
                        help="Directory for single-run report files; defaults to ANALYZER_OUTPUT")
    parser.add_argument("--compare-runs", action=argparse.BooleanOptionalAction, default=None,
                        help="Compare two saved runs deterministically; defaults to ANALYZER_COMPARE_RUNS")
    parser.add_argument("--baseline-artifacts", type=Path,
                        help="Baseline run directory for comparison; defaults to ANALYZER_BASELINE_ARTIFACTS")
    parser.add_argument("--comparison-artifacts", type=Path,
                        help="Later run directory for comparison; defaults to ANALYZER_COMPARISON_ARTIFACTS")
    parser.add_argument("--comparison-output", type=Path,
                        help="Directory for comparison report files; defaults to ANALYZER_COMPARISON_OUTPUT")
    parser.add_argument("--check-endpoint", action="store_true",
                        help="Send a tiny chat request to verify MaaS access; add --artifacts to test the full analysis input")
    parser.add_argument("--facts-only", action=argparse.BooleanOptionalAction, default=None,
                        help="Generate deterministic facts without calling MaaS; defaults to ANALYZER_FACTS_ONLY")
    parser.add_argument("--ragas", action=argparse.BooleanOptionalAction, default=None,
                        help="Add independent Ragas faithfulness/context-recall diagnostics; defaults to ANALYZER_RAGAS")
    parser.add_argument("--ragas-limit", type=int, default=None,
                        help="Number of selected examples for Ragas, from 1 to 6; defaults to ANALYZER_RAGAS_LIMIT")
    parser.add_argument("--env-file", type=Path,
                        help="Dotenv file with paths and MaaS settings (default: .env)")
    args = parser.parse_args(argv)
    try:
        comparison_mode, default_baseline, default_comparison, default_comparison_output = (
            load_comparison_options(args.env_file or Path(".env"))
        )
    except ConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.compare_runs is None:
        args.compare_runs = comparison_mode
    args.baseline_artifacts = args.baseline_artifacts or default_baseline
    args.comparison_artifacts = args.comparison_artifacts or default_comparison
    args.comparison_output = args.comparison_output or default_comparison_output
    if args.check_endpoint:
        if args.compare_runs or args.output is not None or args.facts_only or args.ragas:
            parser.error("--check-endpoint accepts --env-file and optional --artifacts; no comparison, output, facts-only, or Ragas options are needed")
        try:
            if args.env_file is not None and not args.env_file.is_file():
                raise ConfigurationError("The requested --env-file does not exist")
            settings = load_settings(args.env_file or Path(".env"))
            if args.artifacts is not None:
                facts = compute_facts(load_bundle(args.artifacts))
                result = check_endpoint(settings, facts=facts)
            else:
                result = check_endpoint(settings)
        except (ArtifactError, ConfigurationError, LLMError, OSError) as exc:
            print(str(exc) if not isinstance(exc, OSError) else "A local file or certificate could not be read", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0

    if args.compare_runs:
        if (args.artifacts is not None or args.output is not None or args.facts_only is not None
                or args.ragas is not None or args.ragas_limit is not None):
            parser.error("comparison mode uses --baseline-artifacts, --comparison-artifacts, and --comparison-output; single-run and model-analysis options are not allowed")
        if (args.baseline_artifacts is None or args.comparison_artifacts is None
                or args.comparison_output is None):
            parser.error("provide comparison paths or set ANALYZER_BASELINE_ARTIFACTS, ANALYZER_COMPARISON_ARTIFACTS, and ANALYZER_COMPARISON_OUTPUT")
        output = args.comparison_output.resolve()
        baseline_path = args.baseline_artifacts.resolve()
        comparison_path = args.comparison_artifacts.resolve()
        if output.is_relative_to(baseline_path) or output.is_relative_to(comparison_path):
            parser.error("--comparison-output must be outside both source artifact directories")
        try:
            output.mkdir(parents=True, exist_ok=True)
            for name in ("baseline-facts.json", "comparison-facts.json", "comparison.json",
                         "report.json", "report.md", "analysis_error.json"):
                (output / name).unlink(missing_ok=True)
        except OSError:
            print("Cannot prepare the comparison output directory.", file=sys.stderr)
            return 1
        try:
            baseline_bundle = load_bundle(args.baseline_artifacts)
            comparison_bundle = load_bundle(args.comparison_artifacts)
            baseline_facts = compute_facts(baseline_bundle)
            comparison_facts = compute_facts(comparison_bundle)
            comparison = compare_runs(baseline_bundle, baseline_facts, comparison_bundle, comparison_facts)
            _write(output / "baseline-facts.json", baseline_facts.model_dump(mode="json"))
            _write(output / "comparison-facts.json", comparison_facts.model_dump(mode="json"))
            _write(output / "comparison.json", comparison.model_dump(mode="json"))
            report = {
                "schema_version": "1", "analyzer_version": __version__,
                "created_at": datetime.now(timezone.utc).isoformat(), "mode": "run_comparison",
                "baseline_root": str(args.baseline_artifacts),
                "comparison_root": str(args.comparison_artifacts),
                "baseline_facts_file": "baseline-facts.json",
                "comparison_facts_file": "comparison-facts.json",
                "comparison_file": "comparison.json", "analysis": None,
                "provenance": {"request_count": 0},
            }
            _write(output / "report.json", report)
            (output / "report.md").write_text(render_comparison_markdown(
                comparison, baseline_facts=baseline_facts, comparison_facts=comparison_facts,
            ))
        except (ArtifactError, LLMError, RagasError, ReportError, OSError, ValueError) as exc:
            error = {"status": "analysis_failed", "error_type": type(exc).__name__,
                     "message": str(exc) if not isinstance(exc, OSError) else "A local file or certificate could not be read/written"}
            _write(output / "analysis_error.json", error)
            print(error["message"], file=sys.stderr)
            return 1
        print(f"Compared {len(comparison.candidates)} matching candidates.")
        print(f"Report: {output / 'report.md'}")
        return 0
    if args.artifacts is None or args.output is None:
        try:
            default_artifacts, default_output = load_paths(args.env_file or Path(".env"))
        except ConfigurationError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        args.artifacts = args.artifacts or default_artifacts
        args.output = args.output or default_output
    if args.artifacts is None or args.output is None:
        parser.error("provide --artifacts/--output or set ANALYZER_ARTIFACTS/ANALYZER_OUTPUT")
    if args.facts_only is None or args.ragas is None or args.ragas_limit is None:
        try:
            default_facts_only, default_ragas, default_ragas_limit = load_analysis_options(
                args.env_file or Path(".env")
            )
        except ConfigurationError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        args.facts_only = default_facts_only if args.facts_only is None else args.facts_only
        args.ragas = default_ragas if args.ragas is None else args.ragas
        args.ragas_limit = default_ragas_limit if args.ragas_limit is None else args.ragas_limit
    if args.facts_only and args.ragas:
        parser.error("--ragas requires model access; it cannot be combined with --facts-only")
    if not 1 <= args.ragas_limit <= 6:
        parser.error("--ragas-limit must be between 1 and 6")
    output = args.output.resolve()
    if output.is_relative_to(args.artifacts.resolve()):
        parser.error("--output must be outside the source artifact directory")
    try:
        output.mkdir(parents=True, exist_ok=True)
        for name in ("facts.json", "report.json", "report.md", "analysis_error.json"):
            (output / name).unlink(missing_ok=True)
    except OSError:
        print("Cannot prepare the output directory.", file=sys.stderr)
        return 1
    try:
        bundle = load_bundle(args.artifacts)
        facts = compute_facts(bundle)
        _write(output / "facts.json", facts.model_dump(mode="json"))
        analysis, provenance = None, {"request_count": 0}
        if args.ragas:
            if args.env_file is not None and not args.env_file.is_file():
                raise ConfigurationError("The requested --env-file does not exist")
            settings = load_settings(args.env_file or Path(".env"))
            append_ragas_facts(facts, evaluate_ragas(facts, settings, limit=args.ragas_limit))
            _write(output / "facts.json", facts.model_dump(mode="json"))
        if not args.facts_only:
            if args.env_file is not None and not args.env_file.is_file():
                raise ConfigurationError("The requested --env-file does not exist")
            settings = load_settings(args.env_file or Path(".env"))
            analysis, provenance = explain(facts, bundle, settings)
        report = {
            "schema_version": "1", "analyzer_version": __version__,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": "facts_only" if args.facts_only else ("llm_ragas" if args.ragas else "llm"),
            "facts_file": "facts.json",
            "analysis": analysis.model_dump(mode="json") if analysis else None, "provenance": provenance,
            "ragas": facts.ragas.model_dump(mode="json") if facts.ragas else None,
        }
        markdown = render_markdown(facts, output, analysis)
        _write(output / "report.json", report)
        (output / "report.md").write_text(markdown)
    except (ArtifactError, ConfigurationError, LLMError, RagasError, ReportError, OSError) as exc:
        # No response bodies, request headers, or credential-bearing configuration are persisted.
        error = {"status": "analysis_failed", "error_type": type(exc).__name__,
                 "message": str(exc) if not isinstance(exc, OSError) else "A local file or certificate could not be read/written"}
        for name in ("report.json", "report.md"):
            (output / name).unlink(missing_ok=True)
        _write(output / "analysis_error.json", error)
        print(error["message"], file=sys.stderr)
        return 1
    print(f"Read {len(facts.candidates)} candidates and {facts.total_examples} answers.")
    if facts.ragas:
        print(f"Ragas: {len(facts.ragas.results)} independent metric checks.")
    print(f"Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
