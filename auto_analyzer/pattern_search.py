"""Build executable parent configurations and a compact tool menu from one AutoRAG leaderboard."""

from copy import deepcopy

from . import agent_trials, source_kit
from .passage_boundaries import inspect_boundaries
from .selection import stack_options
from .rebuild_policy import trial_offers
from .tuning import make_plan, validate_benchmark


def _connections(bundle, candidate):
    params = bundle.resolve(candidate.pattern_ref).get("indexing", {}).get("pipeline_spec", {}).get("parameters", {})
    return params.get("db_secret_name"), params.get("maas_secret_name")


def sibling_config(bundle, winner, candidate, original):
    """Reuse the exported agentic runtime and shared connections, replacing pattern-specific settings."""
    pattern = candidate.pattern
    settings = pattern.settings
    store = settings["store_binding"]
    if (pattern.template_id != original["template_id"] or store["provider_type"] != "milvus"
            or not store["collection_name"]):
        raise ValueError("Incompatible starter-kit template or Milvus collection")
    for role in ("generation", "embedding"):
        if settings[role].get("binding") != winner.pattern.settings[role].get("binding"):
            raise ValueError(f"Different {role} endpoint binding from the exported kit")
    if _connections(bundle, candidate) != _connections(bundle, winner):
        raise ValueError("Different database or model connection from the exported kit")

    config = deepcopy(original)
    gen, emb = settings["generation"], settings["embedding"]
    config["generation"].update({k: gen[k] for k in ("model_id", "temperature", "max_completion_tokens")})
    if "language" in gen or "language" in winner.pattern.settings["generation"]:
        lang = gen.get("language", {})
        if isinstance(lang, str):
            lang = {"name": lang}
        config["generation"].update(language_code=lang.get("code", ""), language_name=lang.get("name") or "auto")
    config["prompts"] = {"system_message": gen["system_message_text"], "user_message_template": gen["user_message_text"],
                        "context_template": gen["context_template_text"]}
    params = emb["embedding_params"]
    config["embedding"].update(model_id=emb["model_id"], dimension=params["embedding_dimension"])
    config["embedding"].pop("context_length", None)
    if params.get("context_length") is not None:
        config["embedding"]["context_length"] = params["context_length"]
    retrieval = settings["retrieval"]
    if not retrieval.get("number_of_chunks") or not retrieval.get("method"):
        raise ValueError("Missing retrieval settings")
    config["retrieval"] = dict(search_mode="vector", ranker_strategy="", ranker_k=None, ranker_alpha=None)
    config["retrieval"].update(retrieval)
    config["agentic"] = settings.get("agentic", {"enable_context_compression": True})
    config["vector_store"] = store
    return config


def search_parents(bundle, facts, winner, archive, original, winner_plan):
    candidates = {c.pattern.name: c for c in bundle.candidates}
    parents, board = {}, []
    for position, summary in enumerate(facts.candidates, 1):
        candidate = candidates[summary.name]
        row = {"pattern": summary.name, "rank": candidate.pattern.rank or (position if summary.objective_score is not None else None), "score": summary.objective_score,
               "metrics": {m.name: m.mean for m in summary.metrics}}
        board.append(row)
        if candidate is winner:
            config, plan = original, winner_plan
        else:
            try:
                if summary.objective_score is None:
                    raise ValueError("Incomplete or inconsistent objective scores")
                validate_benchmark(bundle, candidate)
                config = sibling_config(bundle, winner, candidate, original)
                plan = make_plan(bundle, facts, candidate, config)
                plan["agent_tools"] = agent_trials.available(archive, bundle, candidate, config)
                plan["passage_boundaries"] = inspect_boundaries(bundle, candidate, plan["evidence"])
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                row["unavailable"] = str(exc)
                continue
        row.update(generation=config["generation"]["model_id"], embedding=config["embedding"]["model_id"],
                   chunking=plan["parent_chunking"], retrieval=config["retrieval"])
        parents[summary.name] = (candidate, config, plan)
    return parents, board


def parent_offers(parents, report):
    options = {}
    unavailable = report.get("unavailable_parents", {})
    trials = [t for t in report["trials"] if t["parent"] not in unavailable]
    rebuild_parent = next((t["parent"] for t in trials if t["change"].get("action") == agent_trials.REBUILD), None)
    for name, (_, config, plan) in parents.items():
        if name in unavailable:
            continue
        own = [t for t in trials if t["parent"] == name]
        offers, rule = trial_offers(plan, own, report["comparisons"])
        if rebuild_parent is not None and rebuild_parent != name:
            offers.pop(agent_trials.REBUILD, None)
        if plan.get("source_repair"):
            offers[source_kit.TRIAL] = [True]
        stacks = stack_options(name, report)
        if stacks:
            offers[agent_trials.STACK] = list(stacks)
        options[name] = (config, dict(plan, agent_tools=offers, rebuild_rule=rule, stacks=stacks))
    return options
