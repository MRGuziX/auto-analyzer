"""Ask the optimization model for one configuration edit after each measured trial."""

import json

from .config import Settings, completion_url
from .llm import LLMError, _client, _post_chat
from .milvus_trials import offered_actions
from . import agent_trials, source_kit

MAX_TRIALS = 5


def propose(config, depths, plan, baseline, comparisons, decisions, values):
    model = values.get("ANALYZER_OPTIMIZER_MODEL") or config["generation"]["model_id"]
    settings = Settings(url=completion_url(values["MAAS_BASE_URL"]), api_key=values["MAAS_API_KEY"],
                        model=model, ca_file=values.get("SSL_CERT_FILE") or None,
                        enable_thinking=False if "qwen3" in model.lower() else None)
    options = plan.get("parent_options")
    fields = "parent, action, value and reason" if options else "action, value and reason"
    instruction = (
        "You optimize an existing retrieval-augmented generation pattern. The evaluator alone scores it. "
        "Choose one new trial from the original config, using the weak-case evidence and the observed "
        f"metric deltas from any prior trials. Return a JSON object with {fields}. "
        "Use action retrieval with an offered integer depth, prompt with a short general instruction to append "
        "to the existing system prompt, or an offered Milvus action with one of its listed values. "
        "reuse-chunk-layout tests another exported collection with the parent's reader and retrieval settings. "
        "hybrid-weight sets the dense fraction of weighted dense and lexical search. "
        "rrf-k sets the reciprocal-rank fusion constant (smaller emphasizes the first hits). "
        "Use offered_agent_tools only with a listed value. select-evidence picks verbatim quotes before answering. "
        "rerank-shortlist ranks a wider pool and keeps the original reader depth. rebuild-chunks creates a "
        "separate index with the proposed chunk size and original overlap; it costs a full corpus embedding pass. "
        "After one rebuild, test any pending applicable reader tools before proposing another. Only propose an "
        "offered follow-up size supported by the development passage evidence in rebuild_rule. "
        "Aim for three distinct, evidence-backed trials when justified. Use stop with null to finish early. "
        "Keep instructions general across users and documents. Never put reference facts in a prompt. "
        "Stop when no further informative trial is justified. Output JSON only."
    )
    history = [{"name": name, "parent": data.get("parent"), "scores": data["candidate"], "delta": data["delta"], "wins": data["wins"], "losses": data["losses"],
                "ties": data["ties"], "generation_seconds": data.get("generation_seconds"),
                "passage_tool_usage": data.get("passage_tool_usage")} for name, data in comparisons.items()]
    # Give the proposer diagnostic signals. References and validation examples stay with the evaluator.
    state = dict(objective=plan["objective"], baseline=baseline["means"], previous_decisions=decisions,
                 measured_trials=history)
    if options:
        instruction += (
            " Review the entire leaderboard and compare the strengths, weaknesses and headroom of its patterns. "
            "For each trial choose the parent pattern and tool together. You may switch parents between trials. "
            "Use an exact parent from options and only its offered actions and values. Use null parent for stop. "
            "Explain why this parent and change could beat the original leaderboard winner. A source-passages "
            "offer with value true repairs cut-off evidence using the source document. Prioritize measured "
            "performance on the shared objective, not just a large gain on a weak parent."
        )
        state.update(leaderboard=plan["leaderboard"], incumbent=plan["pattern"],
                     fresh_parent_scores=plan["fresh_parent_scores"],
                     options={name: _tool_state(cfg, depths, p) for name, (cfg, p) in options.items()})
    else:
        state.update(_tool_state(config, depths, plan))
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": json.dumps(state)}]
    with _client(settings) as client:
        for _ in range(2):
            _, choice = _post_chat(client, settings, messages, 700)
            raw = (choice["message"].get("content") or "").strip()
            if raw.startswith("```") and raw.endswith("```"):
                raw = raw.partition("\n")[2].removesuffix("```").strip()
            try:
                action = json.loads(raw)
                if options:
                    if not isinstance(action, dict) or "parent" not in action:
                        raise ValueError("Supply the parent pattern for this action")
                    parent = action.pop("parent")
                    if parent is None and action.get("action") == "stop":
                        return validate_action(action, config, depths, [])
                    if not isinstance(parent, str) or parent not in options or action.get("action") == "stop":
                        raise ValueError("Choose an available parent, or null for stop")
                    parent_config, parent_plan = options[parent]
                    own = [d for d in decisions if d.get("parent") == parent]
                    change = validate_action(action, parent_config, depths, own, parent_plan["milvus_layouts"],
                                             parent_plan["agent_tools"])
                    return dict(change, parent=parent)
                return validate_action(action, config, depths, decisions, plan.get("milvus_layouts"), plan.get("agent_tools"))
            except (ValueError, KeyError, TypeError) as exc:
                messages.append({"role": "user", "content": f"Invalid or repeated action. {exc}. Return valid JSON."})
    if comparisons or decisions:
        return {"action": "stop", "reason": "The optimizer returned two invalid or repeated proposals."}
    raise LLMError("Optimizer returned two invalid trial decisions")


def _tool_state(config, depths, plan):
    evidence = [{"answer_correctness": c["answer_correctness"], "context_correctness": c["context_correctness"],
                 "missing_terms_in_passages": len(c["present"]), "missing_terms_outside_passages": len(c["absent"]),
                 "follow_up_searches": c["follow_up_searches"]} for c in plan["evidence"]]
    layouts = plan.get("milvus_layouts", {})
    return dict(weak_cases=evidence, offered_milvus_actions=offered_actions(config, layouts), layouts=layouts,
                offered_agent_tools=plan.get("agent_tools", {}), rebuild_rule=plan.get("rebuild_rule", {}),
                original_chunking=plan.get("parent_chunking"), current_retrieval=config["retrieval"],
                offered_depths=[d for d in depths if d != config["retrieval"]["number_of_chunks"]],
                current_system_prompt=config["prompts"]["system_message"])


def validate_action(action, config, depths, decisions, layouts=None, agent_tools=None):
    if not isinstance(action, dict) or set(action) != {"action", "value", "reason"}:
        raise ValueError("Use exactly action, value and reason")
    reason = action["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 1200:
        raise ValueError("Supply a short reason")
    kind, value = action["action"], action["value"]
    milvus = offered_actions(config, layouts or {})
    if kind == "stop" and value is None:
        return {"action": "stop", "reason": reason}
    if kind == source_kit.TRIAL and value is True and (agent_tools or {}).get(kind):
        if any(d.get("action") == kind for d in decisions):
            raise ValueError("Choose a previously untested change")
        return dict(source_kit.proposed_change(), why=reason)
    if kind in agent_trials.TOOLS and any(type(value) is type(v) and value == v
                                           for v in (agent_tools or {}).get(kind, [])):
        change = agent_trials.change(kind, value, reason)
        if any(d.get("action") == kind and d.get("value") == change.get("value") for d in decisions):
            raise ValueError("Choose a previously untested change")
        return change
    if kind == "retrieval" and type(value) is int and value in depths:
        field, old, new = "retrieval.number_of_chunks", config["retrieval"]["number_of_chunks"], value
    elif kind == "prompt" and isinstance(value, str) and 1 <= len(value.strip()) <= 900:
        field, old = "prompts.system_message", config["prompts"]["system_message"]
        new = old.rstrip() + "\n\n" + value.strip()
    elif kind in milvus and any(type(value) is type(v) and value == v for v in milvus[kind]["values"]):
        field = milvus[kind]["field"]
        section, key = field.split(".")
        old, new = config[section].get(key), value
    else:
        raise ValueError("Choose an offered trial and value, a general prompt instruction, or stop")
    if old == new or any(d.get("field") == field and d.get("new") == new for d in decisions):
        raise ValueError("Choose a previously untested change")
    return {"action": kind, "field": field, "old": old, "new": new, "why": reason}
