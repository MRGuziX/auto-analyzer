"""Locate reference wording on the evaluator side. Only counts go to the proposer."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

from .artifacts import ArtifactError, Bundle
from .source_kit import extraction_files


# A sequence made entirely of connective or generic explanatory language is weak evidence
# even when it happens to be rare in a particular export.
FUNCTION_WORDS = set("""
a an the and or but of for at by with into to from on in as is are was were be been being
he she it they their that this these those who which what how will can do does did has have had
his her its also s explains shows show make makes
""".split())


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def spans(text):
    tokens = words(text)
    # Include unigrams for short references and retain phrase boundaries within each passage.
    return {tuple(tokens[i:i + n]) for n in (1, 2, 3) for i in range(len(tokens) - n + 1)}


def reference_spans(text):
    tokens = words(text)
    width = min(3, len(tokens))
    return {tuple(tokens[i:i+width]) for i in range(len(tokens)-width+1)} if width else set()


@dataclass
class CorpusEvidence:
    found: set
    complete: bool
    common: set
    common_words: set


def corpus_spans(bundle):
    wanted = {phrase for row in bundle.benchmark for ref in row.correct_answers for phrase in reference_spans(ref)}
    tracked = wanted | {(token,) for phrase in wanted for token in phrase}
    sizes = {len(p) for p in tracked}
    frequency, title_frequency = Counter(), Counter()
    windows = titles = 0
    complete = bool(bundle.discovered_document_keys)
    files = dict(extraction_files(bundle))
    for key in bundle.discovered_document_keys:
        if key not in files:
            complete = False
            continue
        try:
            doc, _ = Bundle(bundle.root).read(files[key])
        except ArtifactError:
            complete = False
            continue
        if not isinstance(doc, dict):
            complete = False
            continue
        blocks = [b["text"] for b in doc.get("texts", []) if isinstance(b, dict) and isinstance(b.get("text"), str)]
        title = {w for node in doc.get("texts", []) if isinstance(node, dict) and node.get("label") == "title"
                 for w in words(node.get("text", ""))}
        if title:
            title_frequency.update(title)
            titles += 1
        for table in doc.get("tables", []):
            blocks.extend(c.get("text", "") for c in table.get("data", {}).get("table_cells", []))
        if not any(blocks):
            complete = False
        # Adjacent extraction blocks can contain parts of the same answer.
        tokens = words(" ".join(blocks))
        # Assign each n-gram to the window where it starts, including cross-window matches.
        for start in range(0, len(tokens), 128):
            end = min(start + 128, len(tokens))
            present = set()
            for width in sizes:
                for i in range(start, min(end, len(tokens) - width + 1)):
                    phrase = tuple(tokens[i:i + width])
                    if phrase in tracked:
                        present.add(phrase)
            frequency.update(present)
            windows += 1
    found = wanted.intersection(frequency)
    frequent = {p for p, n in frequency.items() if n >= 3 and n >= windows * .10}
    common_words = FUNCTION_WORDS | {p[0] for p in frequent if len(p) == 1}
    if titles >= 2:
        common_words.update(w for w, n in title_frequency.items() if n == titles)
    common = {p for p in wanted if p in frequent or all(w in common_words for w in p)}
    return CorpusEvidence(found, complete, common, common_words)


def trace_rows(bundle, candidate):
    path = bundle.root / Path(bundle.artifacts[candidate.pattern_ref.artifact_id].path).parent / "conversations.json"
    if not path.is_file():
        return {}
    records, _ = Bundle(bundle.root).read(path)
    return {(t.get("conversation_id"), t.get("question")): t for t in records if isinstance(t, dict)}


def route(phrase, post, raw, wide, source, complete, compressed, *, raw_complete=True, fresh_prefix=()):
    """An archived miss needs a comparable, observed wider search to distinguish ranking from indexing."""
    if phrase in post:
        return "reader"
    if raw is None:
        return "unknown"
    if phrase in raw:
        return "compression" if compressed is True else "unknown"
    if not raw_complete or phrase in fresh_prefix or wide is None:
        return "unknown"
    if phrase in wide:
        return "ranking"
    if phrase in source:
        return "source_only"
    return "no_corpus_match" if complete else "unknown"


def locations(candidate, traces, corpus, wide=None):
    counts, by_question, questions = Counter(), Counter(), []
    ignored_total = 0
    for example in candidate.examples:
        row = example.row
        if not example.benchmark_ref:
            continue
        trace = traces.get((row.conversation_id, row.question), {})
        initial = trace.get("initial_retrieval", {})
        searches = [initial, *(trace.get("tool_execution", {}).get("retriever") or [])]
        compressed = trace.get("context_compression_fallback")
        raw = set() if "documents" in initial else None
        raw_complete = raw is not None
        extended = set() if wide is not None else None
        prefix = set()
        for search in searches:
            if raw is not None:
                if search.get("compressed"):
                    raw_complete = False  # Older exports omit pre-compression follow-up passages.
                else:
                    for doc in search.get("documents", []):
                        raw.update(spans(doc.get("text", "")))
            query = search.get("query") or (search.get("input") or {}).get("query")
            if extended is not None:
                if query not in wide:
                    extended = None
                else:
                    prefix.update(wide[query]["prefix"])
                    extended.update(wide[query]["tail"])
        post = set().union(*(spans(c.text) for c in row.answer_contexts))
        answered = spans(row.answer)
        reference_sets = [reference_spans(reference) for reference in row.correct_answers if reference.strip()]
        refs = max(reference_sets, key=lambda s: len(s & answered) / max(1, len(s)), default=set())
        missing = refs - answered
        known_words = corpus.common_words.union(words(row.answer), words(row.question))
        ignored = {p for p in missing if p in corpus.common or all(w in known_words for w in p)}
        ignored_total += len(ignored)
        buckets = Counter(route(p, post, raw, extended, corpus.found, corpus.complete, compressed,
                                raw_complete=raw_complete, fresh_prefix=prefix) for p in missing - ignored)
        scores = {m.name: m.score for m in row.metrics}
        possible = (scores.get("faithfulness") is not None and scores["faithfulness"] >= .8
                    and scores.get("answer_correctness") is not None and scores["answer_correctness"] < .6)
        questions.append({"id": example.id, "locations": dict(buckets), "possible_paraphrase": possible, "low_specificity_spans": len(ignored),
                          "compression_used": compressed})
        counts.update(buckets)
        by_question.update(buckets.keys())
    return {"questions": questions, "summary": {"questions": len(questions), "missing_reference_spans": dict(counts),
            "questions_by_location": dict(by_question), "low_specificity_spans": ignored_total,
            "possible_paraphrases": sum(q["possible_paraphrase"] for q in questions),
            "compression_observed": sum(q["compression_used"] is True for q in questions)}}
