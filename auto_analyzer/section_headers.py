"""Match a retrieved passage to a Docling section using source-only text fingerprints."""

from hashlib import blake2s
import re


def _fingerprints(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    size = 8
    count = len(words) - size + 1
    for start in range(count):
        window = " ".join(words[start:start + size]).encode()
        digest = blake2s(window, digest_size=12).digest()
        # Sample by content, so a match survives different chunk sizes and offsets.
        if digest[0] < 64:
            yield start, count, digest.hex()


def build_index(sections):
    """Each entry is a heading and its reading-order source text. Shared anchors cannot identify a section."""
    anchors, titles = {}, []
    for heading, text in sections:
        section = len(titles)
        titles.append(heading)
        for _, _, digest in _fingerprints(text):
            if anchors.setdefault(digest, section) != section:
                anchors[digest] = -1
    return {"titles": titles, "anchors": {key: i for key, i in anchors.items() if i >= 0 and titles[i]}}


def match_section(text, index):
    if not index:
        return None
    matches = set()
    near_start = near_end = False
    for start, count, digest in _fingerprints(text):
        section = index["anchors"].get(digest)
        if section is None:
            continue
        matches.add(section)
        if len(matches) > 1:
            return None
        near_start |= 3 * start <= count - 1
        near_end |= 3 * start >= 2 * (count - 1)
    if matches and near_start and near_end:
        return index["titles"][matches.pop()]
    return None
