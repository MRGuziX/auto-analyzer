"""A local, read-only-at-serving-time index of conference session abstracts."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3


_SESSION = re.compile(r"^## (.+?)\s*$", re.MULTILINE)
_ABSTRACT = re.compile(r"^### Abstract[^\S\n]*\n(.*?)(?=^#{1,3} |\Z)", re.MULTILINE | re.DOTALL)
_TYPE = re.compile(r"^\*\*Type:\*\* (.+)$", re.MULTILINE)
_EVENT = re.compile(r"\b(session|lab|workshop|talk|keynote|track|breakout)\b", re.I)
_STOP = set("""a an and are as at be by did do does for from how in into is it its of on or
    that the their them these this to was were what which will with would about attendees
    session lab workshop talk keynote track breakout red hat summit""".split())


def _terms(text):
    return [w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in _STOP]


def build_index(path: Path, documents: dict[str, Path]) -> int:
    """Build from source documents only. Callers supply a new database path."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE VIRTUAL TABLE sessions USING fts5(
            document_key UNINDEXED, kind UNINDEXED, title, abstract, tokenize='porter unicode61')""")
        for key, source in documents.items():
            content = source.read_text(encoding="utf-8")
            headings = list(_SESSION.finditer(content))
            for i, heading in enumerate(headings):
                end = headings[i + 1].start() if i + 1 < len(headings) else len(content)
                match = _ABSTRACT.search(content, heading.end(), end)
                if match and match[1].strip():
                    kind = _TYPE.search(content, heading.end(), match.start())
                    db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                               (key, kind[1].strip().lower() if kind else "",
                                heading[1].strip(), match[1].strip("\n ")))
        count, = db.execute("SELECT count(*) FROM sessions").fetchone()
        if not count:
            raise ValueError("No Markdown sessions with a level-two title and a level-three Abstract found")
        return count


def _excerpt(abstract: str, terms: set[str]) -> str:
    """Quote complete source sentences, keeping learning objectives together."""
    lines = [line for line in abstract.splitlines() if line.strip()]
    item_lines = [i for i, line in enumerate(lines) if line.startswith(("\t", "    ", "- ", "• "))]
    items = [lines[i].strip().lstrip("-• ") for i in item_lines]
    if len(items) >= 2:
        # Long agenda bullets often have a concise descriptive label.
        if sum(len(item.split()) for item in items) > 110:
            items = [item.split(": ", 1)[0] for item in items]
        chosen = []
        for item in items:
            if sum(len(x.split()) for x in [*chosen, item]) <= 110:
                chosen.append(item)
        if chosen:
            lead = lines[item_lines[0] - 1] if item_lines[0] else ""
            intro = re.split(r"(?<=[.!?])\s+", lead.strip())[-1]
            prefix = intro + "\n" if intro.endswith(":") and len(intro.split()) <= 30 else ""
            return prefix + "\n".join(f"- {item}" for item in chosen)
    sentences = [s.strip() for line in lines for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)
                 if s.strip() and len(s.split()) <= 95]
    # Prefer sentences containing the requested details. Preserve source order.
    counts = Counter(w for s in sentences for w in set(_terms(s)))
    def relevance(i):
        sentence = sentences[i]
        score = sum(1 / counts[w] for w in set(_terms(sentence)) & terms)
        # For enumeration questions, prioritize an actual list of examples.
        if (terms.intersection({"projects", "tools", "technologies", "features", "examples"})
                and sentence.count(",") >= 2 and re.search(r"\b(like|including|such as)\b", sentence, re.I)):
            score += 2
        return score

    order = sorted(range(len(sentences)), key=relevance, reverse=True)
    selected = []
    words = 0
    for i in order:
        size = len(sentences[i].split())
        if words + size <= 95:
            selected.append(i)
            words += size
        if len(selected) == 3:
            break
    return " ".join(sentences[i] for i in sorted(selected))


@dataclass(frozen=True)
class SessionAnswer:
    answer: str
    context: str
    document_key: str
    title: str


def lookup(path: Path, question: str) -> SessionAnswer | None:
    """Answer single-session content questions when one abstract stands out."""
    if not _EVENT.search(question) or re.search(
        r"\b(when|where|who|time|room|speaker|compare|contrast)\b", question, re.I
    ):
        return None
    terms = set(_terms(question))
    if len(terms) < 2:
        return None
    query = " OR ".join(f'"{t}"' for t in sorted(terms))
    kind = re.search(r"\b(lab|workshop|keynote)\b", question, re.I)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        hits = db.execute("""
            SELECT document_key, title, abstract, bm25(sessions, 0, 0, 4, 1) AS score
            FROM sessions WHERE sessions MATCH ? AND kind LIKE ? ORDER BY score, rowid LIMIT 2
        """, (query, "%" + kind[1].lower() + "%" if kind else "%")).fetchall()
    if not hits:
        return None
    key, title, abstract, score = hits[0]
    if len(hits) > 1 and -score < 1.25 * -hits[1][3]:
        return None
    if len(terms.intersection(_terms(title + " " + abstract))) < 2:
        return None
    excerpt = _excerpt(abstract, terms)
    if not excerpt:
        return None
    return SessionAnswer(f"{title}\n\n{excerpt}", f"{title}\n\n{abstract}", key, title)
