"""Retrieval adapter copied into a generated starter kit with its source index."""

from collections import Counter
from dataclasses import replace
from math import log1p
import re

_STOP = set("a an and are as at be by did do does for from how in into is it its of on or that the "
            "their them these this to was were what which who will with would about".split())


def _terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold())) - _STOP


def _trim(text, budget):
    """Keep a word-aligned prefix within a UTF-8 byte budget."""
    encoded = text.encode()
    if len(encoded) <= budget:
        return text
    prefix = encoded[:budget].decode(errors="ignore")
    return re.sub(r"\S+$", "", prefix).rstrip()


class SourceRetriever:
    def __init__(self, original, index):
        self.original = original
        self.index = index
        self.frequency = Counter()
        self.count = 0
        for entries in index.values():
            for anchor, (heading, _) in entries.items():
                self.frequency.update(_terms(anchor) | _terms(heading))
                self.count += 1

    def retrieve(self, query, **kwargs):
        hits = self.original.retrieve(query, **kwargs)
        candidates = []
        query_terms = _terms(query)
        weights = {t: log1p((self.count + 1) / (self.frequency[t] + 1)) for t in query_terms}
        for rank, chunk in enumerate(hits):
            anchor = re.split(r"\n\s*\n", chunk.text.strip())[-1]
            key = chunk.metadata.get("document_id")
            entry = self.index.get(key, {}).get(" ".join(anchor.split()))
            heading = entry[0] if entry else " ".join(re.findall(r"^#{1,6}\s+(.+)$", chunk.text, re.M))
            title = _terms(heading)
            body = _terms(anchor if entry else chunk.text)
            score = sum(w * ((t in title) + (t in body)) for t, w in weights.items())
            candidates.append((score, -rank, anchor, entry))
        if not candidates:
            return hits
        score, negative_rank, anchor, entry = max(candidates)
        if not score or not entry:
            return hits
        rank = -negative_rank
        heading, following = entry
        if any(" ".join(following.split()) in " ".join(h.text.split()) for h in hits):
            return hits
        # Spend the original retrieval's text budget on the complete evidence first.
        # Preserve the original document IDs and the relative order of other hits.
        budget = sum(len(h.text.encode()) for h in hits)
        expansion = "\n\n".join(s for s in (heading, anchor, following) if s)
        if len(expansion.encode()) > budget:
            return hits
        metadata = dict(hits[rank].metadata, source_passage_completed=True)
        result = [replace(hits[rank], text=expansion, metadata=metadata)]
        budget -= len(expansion.encode())
        for i, chunk in enumerate(hits):
            if i != rank:
                text = _trim(chunk.text, budget)
                if text:
                    result.append(chunk if text == chunk.text else replace(chunk, text=text))
                    budget -= len(text.encode())
        return result


def initialize_retriever(*args, **kwargs):
    from .source_passage_index import INDEX
    from .tools import initialize_retriever as original

    return SourceRetriever(original(*args, **kwargs), INDEX)
