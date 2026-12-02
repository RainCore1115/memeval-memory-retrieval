#!/usr/bin/env python3
"""Retrieve evidence from one memory snapshot using the Python standard library."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from math import log
import os
from pathlib import Path
import re
import sys


WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP = frozenset("""
    a about again all am an any are as at be been being both but by can could did
    do does doing done for from had has have having he her here him his how i if
    in into is it its just let like me might more most my need not of on one only
    or our out really s said she should so some still t than that the their them
    then there these they thing this those through to too up us use used using
    ve very want was we well were what when where which who why will with would
    you your re ll m d also actually back currently now please recently today
    anymore days think thinking basically something anything get make know
    tell give good suggest stuff instead explain
""".split())

OPEN_QUESTION_INVENTORY = frozenset({"open", "unresolv", "unanswer", "outstand", "question", "list", "remain"})
LOCATION_FACT = re.compile(
    r"\b(?:live[sd]? in|(?:moved|relocated) to|(?:am|is|are) based in|settled in)\s+"
    r"(?:the\s+)?[A-ZÀ-ÖØ-Þ][^\W\d_]+"
)


@lru_cache(maxsize=8192)
def stem(word):
    """Strip common English inflections and a few noun-forming suffixes."""
    if not word.isalpha() or len(word) <= 3:
        return word

    if len(word) > 4 and word.endswith(("ies", "ied")):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith(("ches", "shes", "xes", "sses", "zzes", "oes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    elif word.endswith(("ing", "ed")):
        root = word[:-3] if word.endswith("ing") else word[:-2]
        if len(root) >= 3 and any(c in "aeiouy" for c in root):
            if root[-1] == root[-2] and root[-1] in "bdgmnprt":
                root = root[:-1]
            word = root

    # Remove derivational endings after inflections so plural nouns and
    # inflected verbs can share a stem. Keep at least four letters of the root.
    for suffix in ("ancy", "ency", "ance", "ence", "ure"):
        if word.endswith(suffix):
            root = word[:-len(suffix)]
            if len(root) >= 4 and root[-1] not in "aeiouy" and any(c in "aeiouy" for c in root):
                return root
    return word


def tokenize(text):
    return tuple(stem(w) for w in WORD.findall(text.casefold()) if w not in STOP)


def domains(scopes):
    return {s for s in scopes or () if s.startswith("domain:")}


@dataclass
class Memory:
    id: str
    attrs: dict
    owned: bool
    in_scope: bool
    body: frozenset
    names: tuple
    labels: frozenset
    session: str
    text: str

    @classmethod
    def from_event(cls, event, user, scope):
        attrs = event.get("attributes") or {}
        event_scope = domains(attrs.get("scope"))
        phrases = (attrs.get("canonical_name") or "", *(attrs.get("aliases") or ()))
        names = tuple(words for phrase in phrases if (words := tokenize(phrase)))
        return cls(
            event["id"], attrs, event["owner"] == user,
            not (scope and event_scope and scope.isdisjoint(event_scope)),
            frozenset(tokenize(event["content"])), names,
            frozenset(word for name in names for word in name), event["session_id"],
            event["content"],
        )

    @property
    def eligible(self):
        a = self.attrs
        return (
            self.owned and self.in_scope
            and a.get("epistemic_status") not in {"superseded", "archived"}
            and not a.get("superseded_by") and not a.get("resolved_at")
            and a.get("type") != "open_question" and not a.get("pinned")
            and "user:universal" not in (a.get("scope") or ())
        )


@lru_cache(maxsize=8192)
def trigrams(word):
    return frozenset(word[i:i + 3] for i in range(len(word) - 2))


def edit_distance(left, right):
    """Count insertions, deletions, substitutions and adjacent transpositions."""
    previous = list(range(len(right) + 1))
    older = previous
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            distance = min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b))
            if i > 1 and j > 1 and a == right[j - 2] and b == left[i - 2]:
                distance = min(distance, older[j - 2] + 1)
            row.append(distance)
        older, previous = previous, row
    return previous[-1]


@lru_cache(maxsize=32768)
def similarity(query_word, memory_word, *, name=False):
    if query_word == memory_word:
        return 1.0
    short, long = sorted((query_word, memory_word), key=len)
    size, gap = len(short), len(long) - len(short)
    # Short abbreviations and chapter numbers need exact spelling.
    if size < 4 or short.isdecimal() or long.isdecimal():
        return 0.0
    if size >= 5 and (long.startswith(short) or (name and short in long)):
        if size / len(long) >= (0.66 if name else 0.8):
            return 0.9 if name else 0.76
    allowed = 2 if name and size >= 8 else 1
    if gap > allowed:
        return 0.0
    if size < 6:
        # An insertion/deletion is useful even in shortish names. Substituting
        # one of a few letters is easily a different word.
        if gap and any(long[:i] + long[i + 1:] == short for i in range(len(long))):
            return 0.88 if name else 0.72
        return 0.0
    a, b = trigrams(short), trigrams(long)
    overlap = 2 * len(a & b) / (len(a) + len(b))
    if short[0] != long[0] and overlap < 0.4:
        return 0.0
    distance = edit_distance(short, long)
    if distance == 1:
        return 0.9 if name else 0.76
    if distance <= allowed and (overlap >= 0.45 or short[:2] == long[:2]):
        return 0.82
    if name and size >= 8 and overlap >= 0.76:
        return 0.8
    return 0.0


@dataclass
class Match:
    memory: Memory
    score: float
    coverage: float
    anchors: frozenset
    name_quality: float


def name_match(memory, spans, terms):
    """Find the best full name or alias, including in a longer query."""
    # A single-word alias taken from a preference or decision's longer name
    # may name its topic rather than the claim. When the query uses that
    # alias literally, require the remaining terms to support the claim.
    unsupported_topics = set()
    if len(terms) > 1 and memory.attrs.get("type") in {"preference", "decision"}:
        canonical = tokenize(memory.attrs.get("canonical_name") or "")
        if len(canonical) > 1 and set(terms) - (memory.body | memory.labels):
            unsupported_topics = {
                name[0] for name in memory.names if len(name) == 1 and name[0] in canonical
            }
    best = 0.0
    for index, name in enumerate(memory.names):
        # A singleton repeated inside a longer alias often names a broad
        # category. It alone is weaker evidence in a query with qualifiers.
        generic = (index > 0 and len(name) == 1 and len(terms) > 1
                   and any(len(alias) > 1 and name[0] in alias for alias in memory.names[1:]))
        for span in spans.get(len(name), ()):
            if len(span) == 1 and span[0] in unsupported_topics:
                # A fuzzy hit on another alias cannot override a known topic.
                continue
            quality = min(similarity(q, w, name=True) for q, w in zip(span, name))
            if generic:
                quality *= 0.65
            best = max(best, quality)
    return best


def match(memory, spans, terms, weights, vocabulary, location):
    name_quality = name_match(memory, spans, terms)
    # In raw memories, a concrete location statement can support a location
    # question whose words are absent ("where" versus "relocated to").
    if location and LOCATION_FACT.search(memory.text):
        return Match(memory, 2.0, 1.0, frozenset(terms), name_quality)

    total = covered = 0.0
    anchors = set()
    for q in terms:
        if q in memory.labels:
            label = 1.0
        else:
            label = max((similarity(q, w, name=True) for w in memory.labels), default=0.0)
        if q in memory.body:
            body = 1.0
        elif label or q in vocabulary:
            body = 0.0
        else:
            body = max((similarity(q, w) for w in memory.body), default=0.0)
        quality = max(label, body)
        if quality:
            anchors.add(q)
            covered += quality * weights[q]
            total += max(1.45 * label, body) * weights[q]

    coverage = covered / sum(weights.values())
    return Match(memory, total + 2.2 * name_quality, coverage, frozenset(anchors), name_quality)


def successor(match_, by_id):
    """Follow references defensively and stay within the owner and scope."""
    seen = {match_.memory.id}
    target = match_.memory.attrs.get("superseded_by")
    while target and target not in seen and target in by_id:
        entry = by_id[target]
        if not entry.memory.owned or not entry.memory.in_scope:
            return None
        if entry.memory.eligible:
            return entry
        seen.add(target)
        target = entry.memory.attrs.get("superseded_by")
    return None


def retrieve(data):
    request = data["request"]
    limit = min(10, max(0, request.get("budget", {}).get("top_k", 10)))
    query = tokenize(request["query"])
    if not query or not limit:
        return []

    scope = domains(request.get("scope"))
    memories = [Memory.from_event(e, request["user"], scope) for e in data["events"]]
    if not any(m.eligible for m in memories):
        return []
    terms = tuple(sorted(set(query)))
    term_set = set(terms)
    if "question" in term_set and term_set <= OPEN_QUESTION_INVENTORY:
        return []
    counts = Counter(w for m in memories for w in (m.body | m.labels) & term_set)
    vocabulary = frozenset(counts)
    weights = {q: min(2.2, 0.55 + log((len(memories) + 1) / (counts[q] + 1))) for q in terms}
    spans = {n: tuple(query[i:i + n] for i in range(len(query) - n + 1))
             for n in {len(name) for m in memories for name in m.names}}
    location = bool(term_set & {"live", "reside", "locat", "bas"}) and (
        "where" in WORD.findall(request["query"].casefold())
        or bool(term_set & {"city", "town", "country", "location"})
    )
    matches = [match(m, spans, terms, weights, vocabulary, location) for m in memories]
    ranked = [m for m in matches if m.memory.eligible]
    blocked = [m for m in matches if not m.memory.eligible]
    strongest_blocked = max(blocked, key=lambda m: m.score, default=None)

    # A full name can identify the subject even when the rest of the query is
    # conversational. Otherwise require several terms together in one event.
    evidence = [m for m in ranked if m.name_quality >= 0.8 or (
        m.coverage >= 0.55 and (len(m.anchors) >= 2 or len(terms) == 1)
    )]
    if not evidence:
        return []
    top = max(evidence, key=lambda m: m.score)
    if (top.name_quality < 0.8 and strongest_blocked
            and strongest_blocked.score > 1.35 * top.score):
        return []

    by_id = {m.memory.id: m for m in matches}
    inherited = {}
    for source in blocked:
        if source.score and source.memory.owned and source.memory.in_scope:
            target = successor(source, by_id)
            if target:
                inherited[target.memory.id] = max(inherited.get(target.memory.id, 0), source.score)

    def rank(m):
        if m is top:
            return m.score + 0.01
        shared_labels = m.memory.labels & top.memory.labels
        shared_words = m.memory.body & top.memory.body
        relation = 0.12 * len(shared_labels) + 0.06 * min(6, len(shared_words))
        if m.memory.session == top.memory.session:
            relation += 0.05
        return m.score + 0.6 * inherited.get(m.memory.id, 0) + relation

    ordered = sorted(ranked, key=rank, reverse=True)
    return list(dict.fromkeys(m.memory.id for m in ordered if rank(m) > 0.05))[:limit]


def main():
    if len(sys.argv) == 3:
        source, destination = map(Path, sys.argv[1:])
    else:
        (source,) = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input")).glob("*.in")
        destination = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")) / source.with_suffix(".out").name

    with source.open(encoding="utf-8") as handle:
        result = retrieve(json.load(handle))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
