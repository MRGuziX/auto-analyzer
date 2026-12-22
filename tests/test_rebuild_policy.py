from types import SimpleNamespace

from auto_analyzer import agent_trials
from auto_analyzer.passage_tools import EVIDENCE, RERANK
from auto_analyzer.rebuild_policy import rebuild_evidence, trial_offers

REBUILD = agent_trials.REBUILD


def case(key, reference, passage, document="gold"):
    return {"question_id": key, "question": f"Question {key}?", "ground_truths": [reference],
            "ground_truths_context_ids": ["gold"], "contexts": [passage], "context_ids": [document],
            "answer": "unknown", "scores": {"answer_correctness": .5}}


def test_followup_sizes_require_observed_development_passages():
    plan = {"agent_tools": {REBUILD: [128, 256, 1024]}, "parent_chunking": {"chunk_size": 512, "chunk_overlap": 32},
            "milvus_layouts": {"collection": {"pattern": "Sibling", "chunking": {"chunk_size": 1024, "chunk_overlap": 154}}}}
    parent = [case("A", "pilot workshops", "unrelated"), case("B", "key rotation", "Weekly key rotation."),
              case("C", "fleet capacity", "unrelated"), case("D", "lab schedule", "unrelated"),
              case("E", "cache policy", "cache policy", "other")]
    rebuilt = [case("A", "pilot workshops", "Pilot workshops!"), case("B", "key rotation", "unrelated"),
               case("C", "fleet capacity", "unrelated"), case("D", "lab schedule", "lab schedule", "other"),
               case("E", "cache policy", "cache policy")]
    example = SimpleNamespace(benchmark_ref=object(), row=SimpleNamespace(question="Question C?",
                              answer_contexts=[SimpleNamespace(text="fleet capacity", document_key="gold")]))
    bundle = SimpleNamespace(candidates=[SimpleNamespace(pattern=SimpleNamespace(name="Sibling"), examples=[example])])
    evidence = rebuild_evidence(bundle, plan, {"cases": parent}, {"cases": rebuilt}, 128)
    assert evidence["recovered"] == [{"question_id": "A", "phrase": "pilot workshops", "document": "gold"}]
    assert [(m["question_id"], m["observed_size"], m["try_sizes"]) for m in evidence["remaining"]] == [
        ("B", 512, [256]), ("C", 1024, [1024])]


def test_only_measured_applicable_readers_and_size_specific_evidence_unlock_another_build():
    plan = {"agent_tools": {REBUILD: [128, 256, 1024], EVIDENCE: [True], RERANK: [True]}}
    trials, comparisons = [], {}
    def finish(action, value, **result):
        name = f"trial-{len(trials) + 1}"
        trials.append({"name": name, "change": {"action": action, "value": value}})
        comparisons["development-" + name] = result
    def sizes():
        return trial_offers(plan, trials, comparisons)[0].get(REBUILD, [])

    assert sizes() == [128, 256, 1024]
    evidence = {"recovered": [{"question_id": "A"}], "remaining": [{"question_id": "B", "try_sizes": [256]}]}
    finish(REBUILD, 128, rebuild_evidence=evidence)
    assert sizes() == []
    finish(EVIDENCE, True)
    assert sizes() == []
    finish(RERANK, True)
    assert sizes() == [256]
    comparisons.pop("development-trial-3")
    assert sizes() == []  # An attempted but unmeasured reader still counts as pending.
    del plan["agent_tools"][RERANK]
    assert sizes() == [256]  # An unavailable reader places no constraint on this export.
    evidence["recovered"] = []
    assert sizes() == []
    evidence["recovered"] = [{"question_id": "A"}]
    evidence["remaining"] = []
    assert sizes() == []
    comparisons["development-trial-1"] = {"delta": {"context_correctness": .1}}
    assert sizes() == []  # Aggregate gains alone do not establish recovered support.
