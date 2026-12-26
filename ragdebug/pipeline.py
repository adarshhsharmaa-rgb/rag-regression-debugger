"""Deterministic, inspectable retrieval and extractive answering for replay."""

import math
import re
from collections import Counter
from collections.abc import Iterator

STAGES = ("corpus", "chunking", "embedding", "retrieval", "reranking", "generation")

_STOPWORDS = frozenset(
    "a an the and or for of to in on at with is are be do does how what which "
    "where when why can i my we our you your it its".split()
)

# A deliberately small vocabulary makes changes to the vector space reproducible.
_GROUPS = (
    "recover recovery restore restoring",
    "remove delete deletion deleted",
    "retention keep kept retain",
    "project projects workspace workspaces",
    "limit maximum max cap",
    "duration timeout expiration expiry",
    "upload uploads",
    "download downloads",
    "password passphrase",
    "export backup archive",
    "retry retries attempts",
    "cost price pricing fee",
    "free basic starter",
    "pro professional premium",
    "search lookup find",
    "cache caching",
    "delay wait pause",
    "worker workers threads parallelism concurrency",
)
_ALIASES = {term: group.split()[0] for group in _GROUPS for term in group.split()}


def _fields(value, name, expected):
    if not isinstance(value, dict) or value.keys() != set(expected):
        raise ValueError(f"{name} must contain exactly {', '.join(expected)}")


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")


def _text(value, name, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be nonblank and at most {limit} characters")
    if re.search(r"[\ud800-\udfff]", value):
        raise ValueError(f"{name} contains invalid Unicode")


def _windows(pipeline: dict) -> Iterator[tuple[dict, int, int, int]]:
    """Yield word windows as character offsets to preserve the original passage."""
    size = pipeline["chunking"]["size"]
    stride = size - pipeline["chunking"]["overlap"]
    chunks = words = characters = 0
    for doc in pipeline["corpus"]:
        spans = [m.span() for m in re.finditer(r"\S+", doc["text"])]
        for index, start in enumerate(range(0, len(spans), stride)):
            stop = min(start + size, len(spans))
            left, right = spans[start][0], spans[stop - 1][1]
            chunks += 1
            words += stop - start
            characters += right - left + len(doc["title"])
            if chunks > 4096 or words > 100_000 or characters > 1_500_000:
                raise ValueError("Too much expanded context. Increase chunk size or decrease overlap.")
            yield doc, index, left, right
            if stop == len(spans):
                break


def _checked_windows(pipeline: dict) -> list[tuple[dict, int, int, int]]:
    _fields(pipeline, "pipeline", STAGES)
    docs = pipeline["corpus"]
    if not isinstance(docs, list) or len(docs) > 200:
        raise ValueError("corpus must be a list of at most 200 documents")
    seen = set()
    total = 0
    for index, doc in enumerate(docs):
        _fields(doc, f"corpus[{index}]", ("id", "title", "text"))
        for name, limit in (("id", 128), ("title", 256), ("text", 50_000)):
            _text(doc[name], f"corpus[{index}].{name}", limit)
        if doc["id"] in seen:
            raise ValueError("Document IDs must be unique")
        seen.add(doc["id"])
        total += len(doc["title"]) + len(doc["text"])
        if total > 50_000:
            raise ValueError("Corpus titles and text exceed 50,000 characters")

    chunking = pipeline["chunking"]
    _fields(chunking, "chunking", ("size", "overlap"))
    _integer(chunking["size"], "chunking.size", 1, 1024)
    _integer(chunking["overlap"], "chunking.overlap", 0, chunking["size"] - 1)
    for stage, fields, choices in (
        ("embedding", ("mode",), ("literal", "concept")),
        ("retrieval", ("mode", "k"), ("bm25", "vector", "hybrid")),
        ("reranking", ("mode", "keep"), ("relevance", "passthrough", "reverse")),
        ("generation", ("mode",), ("first", "last")),
    ):
        _fields(pipeline[stage], stage, fields)
        if pipeline[stage]["mode"] not in choices:
            raise ValueError(f"{stage}.mode must be one of {', '.join(choices)}")
    _integer(pipeline["retrieval"]["k"], "retrieval.k", 1, 50)
    _integer(pipeline["reranking"]["keep"], "reranking.keep", 1, 50)
    return list(_windows(pipeline))


def validate_pipeline(pipeline: dict) -> None:
    """Reject malformed settings and bound both source size and overlap expansion."""
    _checked_windows(pipeline)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.casefold()) if t not in _STOPWORDS]


def _bm25(query: list[str], documents: list[list[str]]) -> list[float]:
    k1, b = 1.5, 0.75
    n = len(documents)
    average_length = sum(map(len, documents)) / n or 1.0
    frequencies = Counter(term for doc in documents for term in set(doc))
    weights = {
        term: math.log1p((n - df + 0.5) / (df + 0.5))
        for term in set(query)
        if (df := frequencies[term])
    }
    scores = []
    for doc in documents:
        length_penalty = k1 * (1 - b + b * len(doc) / average_length)
        score = sum(
            weights[term] * count * (k1 + 1) / (count + length_penalty)
            for term, count in Counter(doc).items() if term in weights
        )
        scores.append(score)
    return scores


def _cosine(query: list[str], documents: list[list[str]], mode: str) -> list[float]:
    def vector(terms):
        if mode == "concept":
            return Counter(_ALIASES.get(t, t) for t in terms)
        return Counter(terms)

    def norm(counts):
        return math.sqrt(sum(n * n for n in counts.values()))

    target = vector(query)
    length = norm(target)
    scores = []
    for doc in documents:
        counts = vector(doc)
        dot = sum(target[term] * count for term, count in counts.items())
        scores.append(dot / (length * norm(counts)) if dot else 0.0)
    return scores


def _ranking(scores: list[float]) -> list[int]:
    hits = (i for i, score in enumerate(scores) if score > 0)
    return sorted(hits, key=scores.__getitem__, reverse=True)


def _retrieve(query: list[str], chunks: list[dict], pipeline: dict) -> list[dict]:
    if not query or not chunks:
        return []
    documents = [_tokens(c["title"] + " " + c["text"]) for c in chunks]
    mode = pipeline["retrieval"]["mode"]
    if mode == "bm25":
        scores = _bm25(query, documents)
    elif mode == "vector":
        scores = _cosine(query, documents, pipeline["embedding"]["mode"])
    else:
        # Reciprocal rank fusion combines incompatible BM25 and cosine scales.
        scores = [0.0] * len(chunks)
        for branch in (
            _bm25(query, documents),
            _cosine(query, documents, pipeline["embedding"]["mode"]),
        ):
            for rank, i in enumerate(_ranking(branch), 1):
                scores[i] += 1 / (60 + rank)
    return [
        {**chunks[i], "score": scores[i]}
        for i in _ranking(scores)[:pipeline["retrieval"]["k"]]
    ]


def run(question: str, pipeline: dict) -> dict:
    """Rebuild every stage from its snapshot, returning each trace in execution order."""
    _text(question, "question", 2048)
    chunks = [
        {
            "id": f"{doc['id']}:{index}",
            "doc_id": doc["id"],
            "title": doc["title"],
            "text": doc["text"][left:right],
            "score": 0.0,
        }
        for doc, index, left, right in _checked_windows(pipeline)
    ]
    query = _tokens(question)
    retrieved = _retrieve(query, chunks, pipeline)
    ranked = retrieved.copy()
    mode = pipeline["reranking"]["mode"]
    if mode == "relevance":
        terms = set(query)
        ranked.sort(key=lambda c: len(terms.intersection(_tokens(c["title"]))), reverse=True)
    elif mode == "reverse":
        ranked.reverse()
    ranked = ranked[:pipeline["reranking"]["keep"]]

    answer, citation = "", None
    if ranked:
        selected = ranked[0 if pipeline["generation"]["mode"] == "first" else -1]
        answer = re.split(r"(?<=[.!?])\s+", selected["text"], maxsplit=1)[0]
        citation = selected["doc_id"]
    return {
        "chunks": chunks,
        "retrieved": retrieved,
        "ranked": ranked,
        "answer": answer,
        "citation": citation,
    }
