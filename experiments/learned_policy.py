"""Train a tiny replay ranker from scratch, then evaluate it on the fixed suite."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

import torch
from torch import nn

from ragdebug import STAGES, diagnose, run
from ragdebug.benchmark import evaluate
from ragdebug.examples import examples
from ragdebug.learned import features, predict


SEED = 483
ATTEMPTS = 512


def synthetic_pair(rng: Random, number: int) -> dict:
    """Build an observatory configuration question with competing field manuals."""
    station = f"orion{number}"
    subject = rng.choice(("spectra", "images", "telemetry", "frames"))
    term, equivalent = rng.choice((
        ("lookup", "search"), ("keep", "retain"), ("remove", "delete"),
        ("cache", "caching"), ("download", "downloads"), ("timeout", "expiry"),
    ))
    question = f"What is the maximum {subject} {term} setting for {station}?"
    setting = rng.randint(10, 900)
    answer = f"Set the dial to {setting} before starting the next calibration sequence."
    guide = {
        "id": station, "title": f"{station} {subject} {rng.choice((term, equivalent))} cap",
        "text": answer,
    }
    corpus = [guide]
    for i in range(rng.randint(1, 4)):
        other = f"nova{i}"
        topic = rng.choice((f"{subject} {term}", subject, f"{station} setting"))
        instruction = rng.choice((
            f"Use setting {i + 1} during local observations.",
            f"Turn the dial {i + 1} steps before observing the stars.",
            f"The maximum {subject} setting for {other} is {i + 1}.",
        ))
        corpus.append({
            "id": other, "title": f"{other} {topic}",
            "text": instruction,
        })
    rng.shuffle(corpus)
    old = {
        "corpus": corpus,
        "chunking": {"size": 64, "overlap": 0},
        "embedding": {"mode": "concept"},
        "retrieval": {"mode": rng.choice(("vector", "hybrid", "bm25")), "k": 4},
        "reranking": {"mode": rng.choice(("relevance", "passthrough")), "keep": rng.randint(1, 3)},
        "generation": {"mode": "first"},
    }
    edits = {
        "corpus": [
            {**doc, "text": f"Set the dial to {setting + 1} during calibration."}
            if doc is guide else doc for doc in corpus
        ],
        "chunking": {"size": rng.choice((4, 7, 10, 40)), "overlap": 1},
        "embedding": {"mode": "literal"},
        "retrieval": {"mode": rng.choice(("vector", "bm25", "hybrid")), "k": rng.randint(1, 3)},
        "reranking": {"mode": "reverse", "keep": rng.randint(1, 3)},
        "generation": {"mode": "last"},
    }
    changed = rng.sample(STAGES, 3)
    new = {**old, **{stage: edits[stage] for stage in changed}}
    target = {"answer": answer, "citation": station}
    return {
        "question": question, "baseline": old, "candidate": new,
        "expected": {"baseline": target, "candidate": target},
    }


def training_data():
    rng = Random(SEED)
    rows, targets, masks = [], [], []
    questions = set()
    replays = 0
    for number in range(ATTEMPTS):
        case = synthetic_pair(rng, number)
        questions.add(case["question"])
        # Exhaustive diagnosis uses run() to rebuild all seven hybrid pipelines
        # for each eligible regression. Labels come from verified repairs.
        report = diagnose(case, strategy="exhaustive", runner=run)
        if not report["repairs"]:
            continue
        replays += report["replays"]
        rows.append(features(report["baseline"], report["candidate"]))
        targets.append([any(s in group for group in report["repairs"]) for s in STAGES])
        masks.append([s in report["changed"] for s in STAGES])
    x, y, mask = (torch.tensor(data, dtype=torch.float32) for data in (rows, targets, masks))
    assert replays == 7 * len(rows) and len(questions) == ATTEMPTS
    assert torch.all(y.sum(0) > 0), "Every stage should have a positive example"
    return x, y, mask, questions


class LearnedPlanner:
    name = "learned"

    def __init__(self, model):
        self.model = model.eval()

    @torch.inference_mode()
    def __call__(self, *, baseline, candidate, choices, **_):
        x = torch.tensor(features(baseline, candidate), dtype=torch.float32)
        scores = dict(zip(STAGES, self.model(x).tolist()))
        return max(choices, key=lambda group: sum(scores[s] for s in group))


def train() -> tuple[LearnedPlanner, set[str]]:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    x, y, mask, questions = training_data()
    model = nn.Sequential(nn.Linear(x.shape[1], 24), nn.Tanh(), nn.Linear(24, len(STAGES)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
    # Unchanged stages were never eligible for rollback. Don't treat them as negatives.
    objective = nn.BCEWithLogitsLoss(weight=mask, reduction="sum")
    for _ in range(150):
        optimizer.zero_grad()
        loss = objective(model(x), y) / mask.sum()
        loss.backward()
        optimizer.step()
    assert torch.isfinite(loss)
    print(f"Training: {len(x)} regressions from {ATTEMPTS} pairs, {len(x) * 7} replays")
    print("Positive targets:", dict(zip(STAGES, y.sum(0).int().tolist())))
    return LearnedPlanner(model), questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write the trained weights as JSON")
    args = parser.parse_args()
    planner, training_questions = train()
    weights = {key: tensor.tolist() for key, tensor in planner.model.state_dict().items()}
    probes = torch.randint(0, 2, (256, 19)).float()
    portable = torch.tensor([predict(row, weights) for row in probes.tolist()])
    torch.testing.assert_close(portable, planner.model(probes), atol=1e-5, rtol=1e-5)
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    cases = examples()
    assert training_questions.isdisjoint(c["question"] for c in cases)
    print(f"Evaluation: {len(cases)} cases")
    print("Budget  Policy   Recovered  Localized  Replays  Planner calls")
    for budget, policy in product((1, 3, 5), ("ordered", "guided", "learned")):
        if policy == "learned":
            result = evaluate(cases, "guided", budget, planner=planner)
        else:
            result = evaluate(cases, policy, budget)
        assert result["recovered"] == result["localized"]
        print(f"{budget:6}  {policy:7}  {result['recovered']:2}/{result['recoverable']:<2}"
              f"  {result['localized']:9}  {result['replays']:7}  {result['planner_calls']:13}")


if __name__ == "__main__":
    main()
