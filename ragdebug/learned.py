"""CPU inference for the bundled 19 → 24 → 6 replay ranker."""

import json
import math
from functools import lru_cache
from pathlib import Path

from .pipeline import STAGES


def features(before: dict, after: dict) -> list[bool]:
    """Only structural comparisons, without IDs, source labels or raw tokens."""
    answer = before["answer"]
    values = [answer == after["answer"]]
    for key in ("chunks", "retrieved", "ranked"):
        a = [item["text"] for item in before[key]]
        b = [item["text"] for item in after[key]]
        values.extend((
            a == b, sorted(a) == sorted(b), a[:1] == b[:1],
            len(a) < len(b), len(a) > len(b),
            any(answer and answer in passage for passage in b),
        ))
    return values


@lru_cache(maxsize=1)
def _weights() -> dict:
    path = Path(__file__).with_name("data") / "policy.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _linear(inputs, weights, bias):
    return [b + sum(v * w for v, w in zip(inputs, row, strict=True))
            for row, b in zip(weights, bias, strict=True)]


def predict(inputs, weights):
    hidden = _linear(inputs, weights["0.weight"], weights["0.bias"])
    return _linear([math.tanh(x) for x in hidden], weights["2.weight"], weights["2.bias"])


def learned(*, baseline, candidate, choices, **_):
    """Rank only allowed stage combinations. Model scores never determine the verdict."""
    logits = predict(features(baseline, candidate), _weights())
    scores = dict(zip(STAGES, logits, strict=True))
    return max(choices, key=lambda group: sum(scores[s] for s in group))


learned.name = "learned"
