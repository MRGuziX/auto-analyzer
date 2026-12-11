"""Ask the optimization model for one configuration edit after each measured trial."""

import json

from .config import Settings, completion_url
from .llm import LLMError, _client, _post_chat


def propose(config, depths, plan, baseline, comparisons, decisions, values):
    model = values.get("ANALYZER_OPTIMIZER_MODEL") or config["generation"]["model_id"]
    settings = Settings(url=completion_url(values["MAAS_BASE_URL"]), api_key=values["MAAS_API_KEY"],
                        model=model, ca_file=values.get("SSL_CERT_FILE") or None,
                        enable_thinking=False if "qwen3" in model.lower() else None)
    instruction = (
        "You optimize an existing retrieval-augmented generation pattern. The evaluator alone scores it. "
        "Choose one new trial from the original config, using the weak-case evidence and the observed "
        "metric deltas from any prior trials. Return a JSON object with action, value and reason. "
        "Use action retrieval with an offered integer depth, prompt with a short general instruction to append "
        "to the existing system prompt, or stop with a null value. Optimize the given objective. "
        "Keep instructions general across users and documents. Never put reference facts in a prompt. "
        "Stop when no further informative trial is justified. Output JSON only."
    )
    history = [{"name": name, "delta": data["delta"], "wins": data["wins"], "losses": data["losses"],
                "ties": data["ties"]} for name, data in comparisons.items()]
    # Give the proposer diagnostic signals. References and validation examples stay with the evaluator.
    evidence = [{"answer_correctness": c["answer_correctness"], "context_correctness": c["context_correctness"],
                 "missing_terms_in_passages": len(c["present"]), "missing_terms_outside_passages": len(c["absent"]),
                 "follow_up_searches": c["follow_up_searches"]} for c in plan["evidence"]]
    state = dict(objective=plan["objective"], baseline=baseline["means"], weak_cases=evidence,
                 current_depth=config["retrieval"]["number_of_chunks"],
                 offered_depths=[d for d in depths if d != config["retrieval"]["number_of_chunks"]],
                 current_system_prompt=config["prompts"]["system_message"], previous_decisions=decisions,
                 measured_trials=history)
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": json.dumps(state)}]
    with _client(settings) as client:
        for _ in range(2):
            _, choice = _post_chat(client, settings, messages, 700)
            raw = (choice["message"].get("content") or "").strip()
            if raw.startswith("```") and raw.endswith("```"):
                raw = raw.partition("\n")[2].removesuffix("```").strip()
            try:
                action = json.loads(raw)
                change = validate_action(action, config, depths, decisions)
                return change
            except (ValueError, KeyError, TypeError) as exc:
                messages.append({"role": "user", "content": f"Invalid or repeated action. {exc}. Return valid JSON."})
    raise LLMError("Optimizer returned two invalid trial decisions")


def validate_action(action, config, depths, decisions):
    if not isinstance(action, dict) or set(action) != {"action", "value", "reason"}:
        raise ValueError("Use exactly action, value and reason")
    reason = action["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 1200:
        raise ValueError("Supply a short reason")
    kind, value = action["action"], action["value"]
    if kind == "stop" and value is None:
        return {"action": "stop", "reason": reason}
    if kind == "retrieval" and type(value) is int and value in depths:
        field, old, new = "retrieval.number_of_chunks", config["retrieval"]["number_of_chunks"], value
    elif kind == "prompt" and isinstance(value, str) and 1 <= len(value.strip()) <= 900:
        field, old = "prompts.system_message", config["prompts"]["system_message"]
        new = old.rstrip() + "\n\n" + value.strip()
    else:
        raise ValueError("Choose an offered depth, a general prompt instruction, or stop")
    if old == new or any(d.get("field") == field and d.get("new") == new for d in decisions):
        raise ValueError("Choose a previously untested change")
    return {"action": kind, "field": field, "old": old, "new": new, "why": reason}
