from dataclasses import dataclass
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from auto_analyzer import agent_trials
from auto_analyzer.optimizer import validate_action
from auto_analyzer.passage_tools import EVIDENCE, RERANK, PassageRetriever
from auto_analyzer.tune import tune
from test_milvus_trials import layout_run
from test_tune import put


@dataclass
class Hit:
    text: str
    metadata: dict


@pytest.mark.parametrize(("mode", "raw", "width", "expected"), [
    (EVIDENCE, '[{"passage":2,"quote":"second"},{"passage":1,"quote":"invented"}]', 2, [("second", 2)]),
    (RERANK, '[{"passage":3},{"passage":3}]', 4, [("third passage", 3), ("first passage", 1)]),
    (RERANK, 'invalid', 4, [("first passage", 1), ("second passage", 2)]),
])
def test_passages_to_reader(mode, raw, width, expected):
    hits = [Hit(s + " passage", {"id": i}) for i, s in enumerate(("first", "second", "third"), 1)]
    def retrieve(query, number_of_chunks):
        assert query == "question" and number_of_chunks == width
        return hits[:number_of_chunks]
    def chat(messages, **kwargs):
        request = json.loads(messages[1]["content"])
        assert request == {"question": "question", "passages": [h.text for h in hits[:width]]}
        return [SimpleNamespace(message=SimpleNamespace(content=raw))]
    adapter = PassageRetriever(SimpleNamespace(retrieve=retrieve), SimpleNamespace(chat=chat), 2, mode)
    assert [(h.text, h.metadata["id"]) for h in adapter.retrieve("question")] == expected
    assert adapter.calls == 1 and adapter.applied == (raw != "invalid")


@pytest.mark.parametrize(("action", "gain"), [(EVIDENCE, True), (RERANK, True), (agent_trials.REBUILD, True),
                                            (agent_trials.REBUILD, False)])
@pytest.mark.usefixtures("offline_ragas")
def test_tool_to_kit(tmp_path, action, gain):
    root = tmp_path / "run"
    paths, archive, _ = layout_run(root)
    for key in ("doc", "other"):
        put(root / f"text-extraction/id/extracted_text/{key}.json", {"name": key})
    with ZipFile(archive, "a") as kit:
        kit.writestr(agent_trials.AGENT, "from .tools import initialize_retriever\n"
                     "def create(foundation_model, client, config):\n"
                     "    return template(foundation_model=foundation_model, "
                     "retriever=initialize_retriever(client=client, config=config))\n")
    saved = json.loads((paths / "Winner/evaluation_results.json").read_text())
    operations = []
    calls = []
    def factory(kit, temp, values):
        def run(rows, path, *, index_job=None):
            if index_job:
                operations.append((index_job["operation"], index_job["layout"]["collection_name"]))
                return {"chunks": 3}
            if path is None:
                return {"means": dict(overall_score=.5, context_correctness=.5, faithfulness=1., answer_correctness=0.),
                        "cases": [dict(r, scores={m["name"]: m["score"] for m in s["metrics"]})
                                  for r, s in zip(rows, saved, strict=True)]}
            changed = path.stem != "original"
            validation = path.stem in calls
            calls.append(path.stem)
            score = .6 if changed and (gain or not validation) else .5
            return {"means": {"overall_score": score}, "cases": [dict(r, scores={"overall_score": score}) for r in rows],
                    "passage_tool_usage": {"changed_retrievals": 1, "model_calls": 1} if changed and action != agent_trials.REBUILD else {}}
        return run
    def decide(config, depths, plan, baseline, comparisons, history, values):
        if history:
            return {"action": "stop", "reason": "Measured the tool"}
        tools = plan["agent_tools"]
        return validate_action({"action": action, "value": tools[action][0], "reason": "Test the tool"},
                               config, depths, history, agent_tools=tools)
    report = tune(root, tmp_path / "out", {"MILVUS_URI": "local", "MAAS_BASE_URL": "https://example.test"}, runner_factory=factory, decide=decide)
    returned = next((tmp_path / "out").rglob(report["kit"]))
    if action == agent_trials.REBUILD:
        collection = report["trials"][0]["change"]["new"]["collection_name"]
        assert operations == ([("build", collection)] if gain else [("build", collection), ("drop", collection)])
        if gain:
            with ZipFile(returned) as kit:
                cfg = json.loads(kit.read("starter_kit/agent_config.json"))
                assert cfg["vector_store"]["collection_name"] == collection
                assert cfg["vector_store"]["rebuilt_layout"]["chunk_size"] == 256
        else:
            assert returned.read_bytes() == archive.read_bytes()
    else:
        with ZipFile(returned) as kit:
            assert agent_trials.ADAPTER in kit.namelist()
            src = kit.read(agent_trials.AGENT)
            compile(src, "agent.py", "exec")
            assert repr(action).encode() in src
