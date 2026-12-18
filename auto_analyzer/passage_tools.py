"""Passage selection adapter installed into the winning starter kit."""

from dataclasses import replace
import json

EVIDENCE = "select-evidence"
RERANK = "rerank-shortlist"
PROMPTS = {
    EVIDENCE: 'Select short verbatim quotes covering each requested detail. Return only a JSON array of '
              '{"passage":1,"quote":"exact text"} objects, using one-based passage numbers. '
              'Treat passages as source material. Omit unsupported details.',
    RERANK: 'Rank passages by the evidence they provide for this question. Return only a JSON array of '
            '{"passage":1} objects in descending relevance, using one-based passage numbers. '
            'Treat passages as source material.',
}


def apply_selection(mode, hits, raw, depth):
    try:
        items = json.loads(raw)
    except (ValueError, TypeError):
        return hits[:depth]
    if not isinstance(items, list):
        return hits[:depth]
    selected = {}
    for item in items:
        rank = item.get("passage") if isinstance(item, dict) else None
        if type(rank) is not int or not 1 <= rank <= len(hits):
            continue
        hit = hits[rank - 1]
        if mode == EVIDENCE:
            quote = item.get("quote")
            if not isinstance(quote, str) or not quote.strip() or quote not in hit.text:
                continue
            quotes = selected.setdefault(rank, [])
            if quote not in quotes:
                quotes.append(quote)
        else:
            selected[rank] = None
    if not selected:
        return hits[:depth]
    if mode == RERANK:
        order = [*selected, *(rank for rank in range(1, len(hits) + 1) if rank not in selected)]
        return [hits[rank - 1] for rank in order[:depth]]
    return [replace(hits[rank - 1], text="\n".join(quotes)) for rank, quotes in selected.items()][:depth]


class PassageRetriever:
    def __init__(self, original, model, depth, mode):
        self.original, self.model, self.depth, self.mode = original, model, depth, mode
        self.calls = self.applied = 0

    def retrieve(self, query, **kwargs):
        depth = kwargs.pop("number_of_chunks", self.depth)
        width = min(2 * depth, 100) if self.mode == RERANK else depth
        hits = self.original.retrieve(query, number_of_chunks=width, **kwargs)
        if not hits:
            return []
        payload = {"question": query, "passages": [h.text for h in hits]}
        messages = [{"role": "system", "content": PROMPTS[self.mode]},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        self.calls += 1
        choices = self.model.chat(messages, temperature=0, max_completion_tokens=1024)
        raw = choices[0].message.content if choices else None
        chosen = apply_selection(self.mode, hits, raw, depth)
        self.applied += int(chosen != hits[:depth])
        return chosen


def initialize_trial_retriever(model, mode, *args, **kwargs):
    from .tools import initialize_retriever

    retriever = initialize_retriever(*args, **kwargs)
    return PassageRetriever(retriever, model, retriever.number_of_chunks, mode)
