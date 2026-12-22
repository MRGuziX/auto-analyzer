"""Regression coverage for measured proposals, replay selection, and serving-kit fidelity."""

from contextlib import nullcontext
from dataclasses import dataclass
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from auto_analyzer import agent_trials, optimizer
from auto_analyzer.diagnostics import config_facts
from auto_analyzer.evidence import route
from auto_analyzer.passage_tools import PassageRetriever
from auto_analyzer.report import ReportError, validate_analysis
from auto_analyzer.schemas import Analysis
from auto_analyzer.selection import confirmation_candidates
from auto_analyzer.tune import tune
from test_milvus_trials import layout_run


def test_config_facts_and_inverted_claim(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    a, b = facts.candidates
    a.settings["retrieval"]["number_of_chunks"] = 5
    b.settings["retrieval"]["number_of_chunks"] = 10
    diff = config_facts([b, a])
    assert diff == config_facts([a, b])
    assert diff["retrieval.number_of_chunks"] == {"differs": True, "values": {a.name: 5, b.name: 10}}
    analysis_data["needs_attention"][0]["hypothesis"] = f"The smaller number of retrieved chunks limited {b.name}'s coverage."
    with pytest.raises(ReportError, match="structured facts"):
        validate_analysis(Analysis.model_validate(analysis_data), facts, bundle)


@pytest.mark.parametrize(("hit", "expected"), enumerate(
    ["reader", "compression", "ranking", "source_only", "no_corpus_match"]))
def test_five_locations_and_missing_telemetry(hit, expected):
    p = ("private", "reference", "phrase")
    stages = [{p} if i == hit else set() for i in range(4)]
    assert route(p, *stages, True, True) == expected
    assert route(p, set(), set(), None, {p}, True, False) == "unknown"
    assert route(p, set(), set(), set(), set(), False, False) == "unknown"


def test_catalog_recovers_duplicate_and_malformed_response_without_spending_a_trial(monkeypatch):
    cfg = {"generation": {"model_id": "model"}, "retrieval": {"number_of_chunks": 3},
           "prompts": {"system_message": "Ground answers."}}
    plan = {"evidence": [], "objective": "answer_correctness", "agent_tools": {}, "milvus_layouts": {}}
    options = {"A": (cfg, plan)}
    previous = [{"action": "retrieval", "parent": "A", "field": "retrieval.number_of_chunks", "new": 5}]
    good = {"parent": "A", "action": "retrieval", "value": 10, "reason": "Increase depth"}
    replies = iter(("bad json", json.dumps(dict(good, value=5)), None))
    def chat(client, settings, messages, tokens):
        choices = json.loads(messages[1]["content"])["remaining_choices"]
        assert {x["value"] for x in choices if x["action"] == "retrieval"} == {10}
        if len(messages) > 2:
            assert "Remaining choices" in messages[-1]["content"]
        valid_id = next(x["choice_id"] for x in choices if x["action"] == "retrieval")
        return {}, {"message": {"content": next(replies) or json.dumps({"choice_id": valid_id, "reason": "Measure"})}}
    monkeypatch.setattr(optimizer, "_client", lambda _: nullcontext())
    monkeypatch.setattr(optimizer, "_post_chat", chat)
    result = optimizer.propose(cfg, [3, 5, 10], dict(plan, parent_options=options, leaderboard=[], pattern="A",
                               fresh_parent_scores={}), {"means": {"answer_correctness": .5}}, {}, previous,
                               {"MAAS_BASE_URL": "https://test.local", "MAAS_API_KEY": "test"})
    assert len(previous) == 1
    assert result["parent"] == "A" and result["new"] == 10


def test_proportional_overlap_and_finalist_policy():
    assert agent_trials.rebuild_overlap({"chunk_size": 256, "chunk_overlap": 32}, 512) == 77
    assert agent_trials.rebuild_overlap({"chunk_size": 256, "chunk_overlap": 48}, 512) == 96
    scores = {"a": {"answer_correctness": .75, "faithfulness": .8},
              "b": {"answer_correctness": .74, "faithfulness": .76}}
    assert confirmation_candidates(scores, "answer_correctness") == ["a", "b"]
    scores["b"]["answer_correctness"] = .70
    assert confirmation_candidates(scores, "answer_correctness") == ["a"]
    scores["b"]["faithfulness"] = .85
    assert confirmation_candidates(scores, "answer_correctness") == ["a", "b"]


def test_headers_for_sections_and_flat_transcripts_without_a_model_call():
    @dataclass
    class Hit:
        text: str
        metadata: dict
    hits = [Hit("agenda", {"document_id": "day.pdf", "heading": "Keynote"}),
            Hit("spoken words", {"document_id": "recording.wav"})]
    tool = PassageRetriever(SimpleNamespace(retrieve=lambda *args, **kwargs: hits), None, 2, "metadata-header")
    assert [h.text for h in tool.retrieve("q")] == ["Source: day.pdf · Keynote\nagenda", "Source: recording.wav\nspoken words"]
    assert tool.calls == 0 and tool.applied == 1
    assert hits[0].text == "agenda"


@pytest.mark.usefixtures("offline_ragas")
@pytest.mark.parametrize("second", ["hybrid-weight", "metadata-header"])
def test_complementary_stack_reuses_one_collection_and_publishes_serving_temperature(tmp_path, second):
    root = tmp_path / "export"
    paths, archive, config = layout_run(root)
    if second == "metadata-header":
        with ZipFile(archive, "a") as kit:
            kit.writestr(agent_trials.AGENT, "from .tools import initialize_retriever\n"
                         "def create(foundation_model, config):\n"
                         "    return template(foundation_model=foundation_model, retriever=initialize_retriever(config=config))\n")
    original_temperature = config["generation"]["temperature"]
    for key in ("doc", "other"):
        path = root / f"text-extraction/id/extracted_text/{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"texts":[{"text":"source text"}]}')
    records = json.loads((paths / "Winner/evaluation_results.json").read_text())
    operations, measured = [], []
    def factory(kit, temp, values):
        def run(rows, path, *, index_job=None):
            if index_job:
                operations.append(index_job["operation"])
                return {"chunks": 3}
            if path is None:
                return {"means": {"overall_score": .5, "context_correctness": .5, "faithfulness": 1., "answer_correctness": 0.},
                        "cases": [dict(row, scores={m["name"]: m["score"] for m in saved["metrics"]})
                                  for row, saved in zip(rows, records, strict=True)]}
            cfg = json.loads(path.read_text())
            assert cfg["generation"]["temperature"] == 0.
            scores = {"original": (.5, .5), "trial-1": (.8, .45), "trial-2": (.45, .82),
                      "trial-3": (.3, .5), "trial-4": (.82, .82)}[path.stem]
            if path.stem == "trial-4":
                assert cfg["vector_store"]["collection_name"].startswith("ai4rag_trial_")
                if second == "metadata-header":
                    assert (kit / "src/agentic_rag/section_header_index.py").is_file()
                    assert cfg["retrieval"]["metadata_header"] is True
                else:
                    assert cfg["retrieval"]["ranker_alpha"] == .75
            measured.append(path.stem)
            return {"means": {"overall_score": sum(scores)/2},
                    "passage_tool_usage": {"changed_retrievals": 2, "model_calls": 0}
                    if second == "metadata-header" and path.stem in ("trial-2", "trial-4") else {},
                    "cases": [dict(r, scores={"overall_score": v}, retrieval_trace={"compression_used": False})
                              for r, v in zip(rows, scores, strict=True)]}
        return run
    def decide(cfg, depths, plan, baseline, pairs, decisions, values):
        i = len(decisions)
        if i == 4:
            return {"action": "stop", "reason": "Measured the stack"}
        action, value = [("rebuild-chunks", 256), (second, True if second == "metadata-header" else .75), ("retrieval", 4),
                         ("stack-winners", "trial-1+trial-2")][i]
        menu = plan["parent_options"]["Winner"][1]
        assert ("stack-winners" in menu["agent_tools"]) == (i == 3)
        return dict(optimizer.validate_action({"action": action, "value": value, "reason": "Measure on benchmark"},
                    cfg, depths, decisions, menu["milvus_layouts"], menu["agent_tools"]), parent="Winner")
    report = tune(root, tmp_path / "out", {"MILVUS_URI": "local", "MAAS_BASE_URL": "https://test.local"},
                  runner_factory=factory, decide=decide)
    assert report["selected"] == "trial-4"
    assert operations == ["build"]
    kit = next((tmp_path / "out").rglob("starter_kit.zip"))
    with ZipFile(kit) as z:
        returned = json.loads(z.read("starter_kit/agent_config.json"))
        if second == "metadata-header":
            assert b"'metadata-header'" in z.read(agent_trials.AGENT)
            assert agent_trials.ADAPTER in z.namelist()
    assert returned["generation"]["temperature"] == original_temperature
    assert returned["vector_store"]["rebuilt_layout"]["chunk_size"] == 256
    if second == "metadata-header":
        assert returned["retrieval"]["metadata_header"] is True
        assert returned["vector_store"]["collection_name"] == report["trials"][0]["change"]["new"]["collection_name"]
    else:
        assert returned["retrieval"]["ranker_alpha"] == .75
    trial = report["comparisons"]["development-trial-1"]
    assert [c["metric_deltas"]["overall_score"] for c in trial["cases"]] == [.3, -.05]


@pytest.mark.usefixtures("offline_ragas")
def test_runner_up_can_win_confirmation_and_both_use_the_same_baseline(tmp_path, capsys):
    root = tmp_path / "export"
    paths, _, _ = layout_run(root)
    archived = json.loads((paths / "Winner/evaluation_results.json").read_text())
    calls = []
    def factory(kit, temp, env):
        def run(rows, path):
            if path is None:
                return {"means": {"overall_score": .5, "context_correctness": .5, "faithfulness": 1., "answer_correctness": 0.},
                        "cases": [dict(r, scores={m["name"]: m["score"] for m in s["metrics"]})
                                  for r, s in zip(rows, archived, strict=True)]}
            name = path.stem
            repeat = name in calls
            calls.append(name)
            value = {"original": (.70, .71), "trial-1": (.7298, .714), "trial-2": (.7266, .74)}[name][repeat]
            return {"means": {"overall_score": value}, "seed_status": "MaaS rejected seed 42; fallback to unseeded generation.",
                    "cases": [dict(r, scores={"overall_score": value}) for r in rows]}
        return run
    def decide(cfg, depths, plan, baseline, pairs, history, values):
        if len(history) == 2:
            return {"action": "stop", "reason": "Confirm both"}
        action, value = [("hybrid-weight", .75), ("retrieval", 4)][len(history)]
        return dict(optimizer.validate_action({"action": action, "value": value, "reason": "Measure"},
                                              cfg, depths, history), parent="Winner")
    report = tune(root, tmp_path / "out", {"MILVUS_URI": "local", "MAAS_BASE_URL": "https://test.local"},
                  runner_factory=factory, decide=decide)
    assert calls == ["original", "trial-1", "trial-2", "original", "trial-1", "trial-2"]
    assert report["selected"] == "trial-2" and report["finalists"] == ["trial-1", "trial-2"]
    assert report["confirmed_margin"] == {"winner": "trial-2", "runner_up": "trial-1", "objective_gap": .026}
    from components.optimizer.stage_reports import post_analysis_html
    html = post_analysis_html(report, report["selected"])
    assert "confirmation temperature · 0.0" in html and "serving temperature · 0.2" in html
    assert "0.0260" in html and "MaaS rejected seed 42" in html
    assert "Evaluation validation-trial-2: MaaS rejected seed 42" in capsys.readouterr().out
    assert report["comparisons"]["validation-trial-2"]["baseline"]["overall_score"] == .71


@pytest.mark.parametrize("reject_seed", [True, False])
def test_evaluation_seed_fallback_metering_and_raw_vs_reader(monkeypatch, tmp_path, reject_seed):
    from auto_analyzer import trial_runtime
    calls = []
    class UnsupportedSeed(Exception):
        status_code = 400
    hit = SimpleNamespace(text="raw text before compression", metadata={"document_id": "source"})
    reader_hit = SimpleNamespace(text="compressed text", metadata=hit.metadata)
    def create(**kwargs):
        calls.append(kwargs)
        if "seed" in kwargs and reject_seed:
            raise UnsupportedSeed("seed is unsupported")
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4))
    endpoint = SimpleNamespace(create=create)
    model = SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(completions=endpoint)))
    model.chat = lambda **kwargs: endpoint.create(**kwargs)
    retriever = SimpleNamespace(retrieve=lambda q: [hit])
    def generate(q):
        model.chat()
        retriever.retrieve(q)
        return {"answer": "reply", "reference_documents": [reader_hit], "conversation": {"context_compression_fallback": True}}
    agent = SimpleNamespace(foundation_model=model, retriever=retriever, generate=generate)
    monkeypatch.setattr(trial_runtime, "_agent", lambda *args: agent)
    monkeypatch.setattr(trial_runtime, "version", lambda _: "test")
    monkeypatch.setattr(trial_runtime, "score", lambda rows: ({}, {row["question_id"]: {} for row in rows}))
    rows = [{"question_id": i, "question": "query"} for i in (1, 2)]
    result = trial_runtime.evaluate_rows(rows, tmp_path / "parent")
    if reject_seed:
        assert calls == [{"seed": 42}, {}, {}] and result["evaluation_seed"] is None
        assert "MaaS rejected seed 42" in result["seed_status"]
    else:
        assert calls == [{"seed": 42}, {"seed": 42}] and result["evaluation_seed"] == 42
        assert "MaaS accepted seed 42 on all 2 observed" in result["seed_status"]
    assert result["generation_usage"] == {"chat_calls": 2, "metered_calls": 2, "input_tokens": 24,
                                          "output_tokens": 8, "seeded_calls": 0 if reject_seed else 2}
    trace = result["cases"][0]["retrieval_trace"]
    assert trace["raw"][0]["passages"] == [hit.text] and trace["reader"] == [reader_hit.text]
    assert trace["compression_used"] is True


def test_rejected_proposals_stop_gracefully_before_any_measured_trial(monkeypatch):
    messages_seen = []
    def chat(client, settings, messages, tokens):
        messages_seen.append([m["role"] for m in messages])
        return {}, {"message": {"content": '{"choice_id":999,"reason":"invalid"}'}}
    monkeypatch.setattr(optimizer, "_client", lambda _: nullcontext())
    monkeypatch.setattr(optimizer, "_post_chat", chat)
    cfg = {"generation": {"model_id": "model"}, "retrieval": {"number_of_chunks": 3},
           "prompts": {"system_message": "Ground answers."}}
    plan = {"evidence": [], "objective": "overall_score"}
    result = optimizer.propose(cfg, [3, 5], plan, {"means": {"overall_score": .5}}, {}, [],
                               {"MAAS_BASE_URL": "https://test.local", "MAAS_API_KEY": "test"})
    assert result["action"] == "stop"
    assert [r["slot"] for r in plan["rejections"]] == [1, 1, 1]
    assert messages_seen[-1] == ["system", "user", "assistant", "user", "assistant", "user"]


def test_only_parent_with_scored_compression_fallback_gets_catalog_entry(tmp_path):
    from auto_analyzer.artifacts import load_bundle

    paths, archive, cfg = layout_run(tmp_path / "export")
    with ZipFile(archive, "a") as kit:
        kit.writestr(agent_trials.AGENT, "flag = config.enable_context_compression")
    bundle = load_bundle(tmp_path / "export")
    options = {}
    for candidate in bundle.candidates:
        name = candidate.pattern.name
        row = candidate.examples[0].row
        traces = [{"question": row.question, "conversation_id": row.conversation_id,
                   "context_compression_fallback": name == "Donor"},
                  {"question": "unscored", "context_compression_fallback": True}]
        (paths / name / "conversations.json").write_text(json.dumps(traces))
        options[name] = (cfg, {"agent_tools": agent_trials.available(archive, bundle, candidate, cfg)})
    choices = optimizer.proposal_catalog(options, [], [])
    assert [(x["parent"], x["value"]) for x in choices if x["action"] == agent_trials.COMPRESSION] == [("Donor", False)]


def test_generic_source_and_question_wording_are_excluded_from_routes(tmp_path):
    from auto_analyzer.evidence import corpus_spans, locations

    root = tmp_path / "export"
    rows = []
    for i, ref in enumerate(("Red Hat session", "Summit 2026", "recovers 73 records", "repeat my question")):
        row = SimpleNamespace(question="Please repeat my question", answer="unknown", correct_answers=[ref],
                              answer_contexts=[SimpleNamespace(text=ref)], conversation_id=i, metrics=[])
        rows.append(SimpleNamespace(row=row, benchmark_ref=True, id=str(i)))
    for key in ("monday", "tuesday"):
        p = root / f"text-extraction/id/extracted_text/{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"texts": [{"label": "title", "text": "Summit 2026 " + key},
                                           {"text": "Red Hat session " * 170 + "recovers 73 records"}]}))
    bundle = SimpleNamespace(root=root.resolve(), benchmark=[e.row for e in rows], discovered_document_keys=["monday", "tuesday"])
    result = locations(SimpleNamespace(examples=rows), {}, corpus_spans(bundle))
    assert [q["locations"] for q in result["questions"]] == [{}, {}, {"reader": 1}, {}]
    assert result["summary"]["low_specificity_spans"] == 3


def test_header_requires_unique_source_support_across_the_passage():
    from auto_analyzer.section_headers import build_index, match_section

    common = "The opening session will explain the schedule and introduce the speakers for this conference day. " * 3
    first = " ".join(f"alpha{i}" for i in range(100))
    second = " ".join(f"beta{i}" for i in range(100))
    index = build_index([("Observability workshop", common + first), ("Storage workshop", common + second)])
    passage = " ".join(first.split()[8:77])
    assert match_section(common, index) is None
    assert match_section(passage + " " + second, index) is None
    @dataclass
    class Hit:
        text: str
        metadata: dict
    hit = Hit(passage, {"document_id": "summit/day.md", "start_index": -1})
    adapter = PassageRetriever(SimpleNamespace(retrieve=lambda *args, **kwargs: [hit]), None, 1, "metadata-header",
                               {"summit/day.md": index})
    assert adapter.retrieve("question")[0].text.splitlines()[0] == "Source: summit/day.md · Observability workshop"


def test_complementarity_requires_distinct_wins_above_rounding_jitter():
    from auto_analyzer.selection import stack_options

    def record(name, field):
        return {"name": name, "parent": "A", "change": {"field": field}}
    def pair(deltas):
        return {"parent_gain": True, "cases": [{"question_id": i, "delta": v} for i, v in enumerate(deltas)]}
    report = {"trials": [record("a", "retrieval.ranker_alpha"), record("b", "retrieval.metadata_header"),
                         dict(record("c", "prompts.system_message"), skipped="unavailable")],
              "comparisons": {"development-a": pair([.0100, .0001]), "development-b": pair([.0099, .0101])}}
    assert not stack_options("A", report)
    report["comparisons"]["development-b"] = pair([0., .0101])
    assert list(stack_options("A", report)) == ["a+b"]


@pytest.mark.parametrize("fallback", [True, False, None])
def test_stack_with_headers_requires_confirmed_context_fit(fallback):
    from auto_analyzer.tune import _eligible

    change = {"action": "stack-winners", "changes": [{"action": "metadata-header"}, {"action": "rebuild-chunks"}]}
    result = {"passage_tool_usage": {"changed_retrievals": 1}}
    candidate = {"cases": [{"retrieval_trace": {"compression_used": fallback}}]}
    assert _eligible(change, result, candidate) is (fallback is False)
    if fallback is not False:
        assert "overflow" in result["rejection_reason"]
