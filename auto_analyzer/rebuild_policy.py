"""Use paired development passages to decide whether another index build is justified."""

import re

from . import agent_trials, passage_tools
from .tuning import _words


def _tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def _passages(texts, ids):
    return [(key, " " + " ".join(_tokens(text)) + " ") for key, text in zip(ids, texts, strict=True)]


def _missing_phrases(row):
    if row["scores"].get("answer_correctness", 1) >= 1:
        return []
    known = _words(row["question"]) | _words(row["answer"])
    phrases = []
    for reference in row["ground_truths"]:
        tokens = _tokens(reference)
        width = min(5, len(tokens))
        for i in range(len(tokens) - width + 1):
            phrase = " ".join(tokens[i:i + width])
            if _words(phrase) - known:
                phrases.append(phrase)
    return list(dict.fromkeys(phrases))


def _witness(phrases, absent_from, present_in, gold):
    for phrase in phrases:
        needle = f" {phrase} "
        if any(needle in text for _, text in absent_from):
            continue
        for key, text in present_in:
            if key in gold and needle in text:
                return {"phrase": phrase, "document": key}
    return None


def rebuild_evidence(bundle, plan, baseline, candidate, size):
    parent_size = plan["parent_chunking"]["chunk_size"]
    sizes = plan["agent_tools"][agent_trials.REBUILD]
    # An exported sibling can demonstrate that a missed phrase reached the reader at
    # a specific size. Match its other chunking settings and source/embedding inputs.
    siblings = {}
    for layout in plan["milvus_layouts"].values():
        chunks = layout["chunking"]
        other_size = chunks["chunk_size"]
        expected = dict(plan["parent_chunking"], chunk_size=other_size,
                        chunk_overlap=agent_trials.rebuild_overlap(plan["parent_chunking"], other_size))
        if other_size in sizes and chunks == expected:
            siblings[layout["pattern"]] = other_size
    archived = {}
    for pattern in bundle.candidates:
        if pattern.pattern.name in siblings:
            for e in pattern.examples:
                if e.benchmark_ref is not None:
                    archived.setdefault(e.row.question, []).append((siblings[pattern.pattern.name], e.row.answer_contexts))

    recovered, remaining = [], []
    for parent, rebuilt in zip(baseline["cases"], candidate["cases"], strict=True):
        if not all("contexts" in row and "context_ids" in row for row in (parent, rebuilt)):
            continue
        gold = parent["ground_truths_context_ids"]
        before = _passages(parent["contexts"], parent["context_ids"])
        after = _passages(rebuilt["contexts"], rebuilt["context_ids"])
        qid = parent["question_id"]
        if witness := _witness(_missing_phrases(parent), before, after, gold):
            recovered.append(dict(question_id=qid, **witness))

        missing = _missing_phrases(rebuilt)
        # A size between the two measured layouts can test the tradeoff when the
        # parent retrieved evidence that disappeared in the rebuilt passages.
        between = [n for n in sizes if min(size, parent_size) < n < max(size, parent_size)]
        if between and (witness := _witness(missing, after, before, gold)):
            remaining.append(dict(question_id=qid, observed_size=parent_size, try_sizes=between, **witness))
        for observed_size, contexts in archived.get(parent["question"], []):
            if observed_size == size:
                continue
            passages = _passages([c.text for c in contexts], [c.document_key for c in contexts])
            if witness := _witness(missing, after, passages, gold):
                remaining.append(dict(question_id=qid, observed_size=observed_size, try_sizes=[observed_size], **witness))
    return {"recovered": recovered, "remaining": remaining}


def trial_offers(plan, trials, comparisons):
    offers = plan["agent_tools"].copy()
    rebuilds = [t for t in trials if t["change"].get("action") == agent_trials.REBUILD]
    if not rebuilds:
        return offers, {}
    measured = {t["change"].get("action") for t in trials if "development-" + t["name"] in comparisons}
    pending = sorted((passage_tools.PROMPTS.keys() & offers.keys()) - measured)
    first = comparisons.get("development-" + rebuilds[0]["name"], {}).get("rebuild_evidence", {})
    latest = comparisons.get("development-" + rebuilds[-1]["name"], {}).get("rebuild_evidence", {})
    recovered = len(first.get("recovered", []))
    remaining = latest.get("remaining", [])
    tested = {t["change"]["value"] for t in rebuilds}
    suggested = {n for miss in remaining for n in miss["try_sizes"]}
    allowed = [n for n in offers.pop(agent_trials.REBUILD, []) if n in suggested and n not in tested]
    if not pending and recovered and allowed:
        offers[agent_trials.REBUILD] = allowed
    return offers, {"reader_tools_pending": pending, "questions_with_recovered_support": recovered,
                    "questions_with_layout_sensitive_misses": len({m["question_id"] for m in remaining}),
                    "evidence_backed_sizes": sorted(suggested - tested)}
