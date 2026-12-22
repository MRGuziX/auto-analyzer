from dataclasses import dataclass
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from auto_analyzer import source_kit
from auto_analyzer.source_retriever import SourceRetriever
from auto_analyzer.tune import tune
from test_tune import example_run, put


@dataclass
class Chunk:
    text: str
    metadata: dict


def test_retrieval_selects_the_relevant_continuation_and_honors_byte_budget():
    query = "How does the café grinder work?"
    lead = "The café grinder has two stages:"
    details = "Grind the beans, then filter them."
    chunks = [Chunk("Other process details. " * 12, {"document_id": "other"}),
              Chunk(lead, {"document_id": "manual", "sequence_number": 7})]
    def retrieve(q, **kwargs):
        assert q == query and kwargs == {"depth": 2}
        return chunks

    retriever = SourceRetriever(SimpleNamespace(retrieve=retrieve), {"manual": {lead: ["Café grinder", details]}})
    result = retriever.retrieve(query, depth=2)
    assert result[0].text.endswith(details) and result[0].metadata["document_id"] == "manual"
    assert result[0].metadata["source_passage_completed"] and result[0].metadata["sequence_number"] == 7
    assert sum(len(x.text.encode()) for x in result) <= sum(len(x.text.encode()) for x in chunks)
    assert "source_passage_completed" not in chunks[1].metadata
    for text, key in [(" ".join([details] * 500), "manual"), (details, "wrong_doc")]:
        retriever = SourceRetriever(SimpleNamespace(retrieve=retrieve), {key: {lead: ["Café grinder", text]}})
        assert retriever.retrieve(query, depth=2) is chunks


def source_run(tmp_path):
    root = tmp_path / "run"
    archive, _ = example_run(root)
    with ZipFile(archive, "a") as kit:
        kit.writestr(source_kit.PACKAGE + "agent.py", source_kit.IMPORT + b"\n")
    answers = next(root.rglob("evaluation_results.json"))
    rows = json.loads(answers.read_text())
    lead = "The tool can capture:"
    rows[0]["answer_contexts"][0]["text"] = lead
    put(answers, rows)
    blocks = [dict(label=label, text=text, self_ref=f"#/texts/{i}", parent={"$ref": "#/body"})
              for i, (label, text) in enumerate([("section_header", "Tool"), ("text", lead), ("code", "traces and logs")])]
    blocks[0]["level"] = 1
    put(root / "text-extraction/id/extracted_text/other.json",
        dict(schema_name="DoclingDocument", texts=blocks, body={"children": [{"$ref": b["self_ref"]} for b in blocks]}))
    return root, archive, rows


@pytest.mark.parametrize("replay_uses_passage", [True, False])
@pytest.mark.usefixtures("offline_ragas")
def test_source_kit_through_selection_and_publication(tmp_path, replay_uses_passage):
    root, archive, rows = source_run(tmp_path)
    called = []
    def factory(kit, temp, values):
        source = kit / "src/agentic_rag/source_retriever.py"
        def run(questions, config_path):
            if config_path is None:
                return {"cases": [dict(q, scores={m["name"]: m["score"] for m in row["metrics"]})
                                  for q, row in zip(questions, rows, strict=True)],
                        "means": dict(overall_score=.5, answer_correctness=0, faithfulness=1, context_correctness=.5)}
            changed = source.is_file()
            validation = (changed, False) in called
            called.append((changed, validation))
            score = .7 if changed else .5
            used = changed and (not validation or replay_uses_passage)
            return {"cases": [dict(q, scores={"overall_score": score}, source_passages_used=int(used)) for q in questions],
                    "means": {"overall_score": score}}
        return run

    plan = tune(root, tmp_path / "plans", {}, plan_only=True)
    assert list(plan["plan"]["changes"]) == [source_kit.TRIAL, "prompt"]
    settings = dict(MAAS_BASE_URL="https://example.test", MILVUS_URI="test")
    def choose(config, depths, plan, baseline, comparisons, decisions, values):
        if not decisions:
            assert plan["parent_options"]["Winner"][1]["agent_tools"][source_kit.TRIAL] == [True]
            return source_kit.proposed_change()
        assert decisions[0]["action"] == source_kit.TRIAL and "development-trial-1" in comparisons
        return dict(action="stop", reason="Measured the structural change")
    report = tune(root, tmp_path / "out", settings, runner_factory=factory, decide=choose)
    assert called == [(False, False), (True, False), (False, True), (True, True)]
    target = next((tmp_path / "out").rglob("starter_kit.zip"))
    if replay_uses_passage:
        assert report["selected"] == "trial-1"
        with ZipFile(target) as kit:
            assert b"from .source_retriever import initialize_retriever" in kit.read(source_kit.PACKAGE + "agent.py")
            assert b"traces and logs" in kit.read(source_kit.PACKAGE + "source_passage_index.py")
    else:
        assert report["selected"] == "original" and target.read_bytes() == archive.read_bytes()
