import json

import pytest

from auto_analyzer.artifacts import load_bundle
from auto_analyzer.diagnostics import compute_facts


@pytest.fixture
def offline_ragas(monkeypatch):
    from auto_analyzer import ragas, ragas_report
    from test_ragas import FakeMetric

    metrics = [FakeMetric("faithfulness", .4), FakeMetric("context_recall", .9)]
    monkeypatch.setattr(ragas, "_build_components", lambda settings: (object(), metrics, "test"))

    def unavailable(*args):
        raise ragas_report.LLMError("Mock explanation unavailable")
    monkeypatch.setattr(ragas_report, "explain", unavailable)


@pytest.fixture(autouse=True)
def isolate_analysis_options(monkeypatch):
    monkeypatch.setenv("ANALYZER_COMPARE_RUNS", "false")
    monkeypatch.setenv("ANALYZER_FACTS_ONLY", "false")
    monkeypatch.setenv("ANALYZER_RAGAS", "false")
    monkeypatch.setenv("ANALYZER_RAGAS_LIMIT", "2")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def run_dir(tmp_path):
    root = tmp_path / "run"
    benchmark = [
        {"question": "Name the stages", "correct_answers": ["Discover, extract, optimize"],
         "correct_answer_document_keys": ["architecture.md"]},
        {"question": "Name the optimizer", "correct_answers": ["GAM"],
         "correct_answer_document_keys": ["optimization.md"]},
    ]
    for name, scores, size, overall in [("alpha", [0.9, 0.7], 128, 0.6), ("beta", [0.5, 0.7], 512, 0.85)]:
        directory = root / "rag-templates-optimization" / "arbitrary-id" / "rag_patterns" / name
        write_json(directory / "pattern.json", {
            "name": name, "template_id": "agentic_rag", "duration_seconds": 5,
            "settings": {"chunking": {"chunk_size": size, "chunk_overlap": 32},
                         "retrieval": {"number_of_chunks": 5, "search_mode": "hybrid"}},
            "evaluation": {"metrics": [
                {"name": "answer_correctness", "evaluator": "unitxt", "optimization_metric": True,
                 "scores": {"mean": sum(scores) / 2}},
                {"name": "overall_score", "evaluator": "custom", "scores": {"mean": overall}},
            ]},
        })
        write_json(directory / "evaluation_results.json", [
            {"question": row["question"], "correct_answers": row["correct_answers"],
             "answer": "Discover, extract, optimize" if i == 0 else "GAM",
             "answer_contexts": [{"text": "Pipeline: discover, extract, optimize. GAM is the optimizer.",
                                  "document_key": row["correct_answer_document_keys"][0]}],
             "metrics": [{"name": "answer_correctness", "evaluator": "unitxt", "score": scores[i]},
                         {"name": "overall_score", "evaluator": "custom", "score": overall}],
             "conversation_id": f"case-{i}"}
            for i, row in enumerate(benchmark)
        ])
    write_json(root / "documents-discovery" / "id" / "test_data", benchmark)
    write_json(root / "documents-discovery" / "id" / "discovered_documents" / "documents_descriptor.json", {
        "documents": [{"key": "architecture.md"}, {"key": "optimization.md"}, {"key": "uncovered.md"}],
    })
    write_json(root / "text-extraction" / "id" / "component_status" / "component_status.json", {
        "component_id": "text_extraction",
        "stages": [{"id": "extract_documents", "status": {"state": "completed"},
                    "metrics": {"documents_total": 2, "documents_processed": 2, "documents_failed": 0}}],
    })
    write_json(root / "search-space-preparation" / "id" / "search_space_report", {
        "chunk_size": [128, 512], "chunk_overlap": [32, 64], "number_of_chunks": [3, 5],
    })
    write_json(root / "publish-component-stage-map" / "id" / "component_stage_map" / "component_stage_map.json", {
        "kfp_run_id": "synthetic-run",
    })
    return root


@pytest.fixture
def bundle_facts(run_dir):
    bundle = load_bundle(run_dir)
    return bundle, compute_facts(bundle)


@pytest.fixture
def analysis_data(bundle_facts):
    _, facts = bundle_facts
    ref = next(f.id for f in facts.facts if f.category == "selection")
    return {
        "what_worked": [{"title": "Usable candidates", "observation": "Both candidates have evaluated answers.",
                         "hypothesis": None, "refs": [ref]}],
        "needs_attention": [{"title": "Limited evidence", "observation": "Only one exported experiment is available.",
                             "hypothesis": "Results could vary across repeated runs.", "refs": [ref]}],
        "next_experiments": [{"title": "Compare chunk sizes", "action": "compare_parameter",
                              "rationale": "Check whether chunk boundaries affect answer completeness.",
                              "refs": [ref], "candidate": "alpha", "parameter": "chunk_size", "values": [128, 512],
                              "validation_plan": "Hold other settings fixed and repeat the comparison.",
                              "success_measure": "Review supported fact coverage on separate examples.",
                              "tradeoffs": "Larger passages increase the input volume."}],
        "limitations": ["This is a synthetic development example."],
    }
