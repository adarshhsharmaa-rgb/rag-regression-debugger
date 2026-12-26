"""Evaluate replay policies against independently annotated, synthetic cases."""

from collections import Counter

from .examples import examples
from .investigate import MAX_REPLAYS, diagnose


def evaluate(cases: list[dict], strategy: str, budget: int | None, planner=None) -> dict:
    rows = []
    for case in cases:
        truth = case["truth"]
        report = diagnose(
            {k: v for k, v in case.items() if k != "truth"},
            strategy=strategy, budget=budget, planner=planner,
        )
        expected = {frozenset(group) for group in truth["repairs"]}
        found = {frozenset(group) for group in report["repairs"]}
        rows.append({
            "id": case["id"], "status": report["status"], "outcome": report["outcome"],
            "status_correct": report["status"] == truth["status"],
            "recoverable": bool(expected), "localized": bool(found) and found <= expected,
            "expected_repairs": truth["repairs"], "repairs": report["repairs"],
            "replays": report["replays"], "planner_calls": report["planner_calls"],
            "pipeline_runs": report["pipeline_runs"],
        })
    controls = [r for case, r in zip(cases, rows) if case["truth"]["status"] in ("healthy", "updated")]
    verified = sum(row["outcome"] == "recovered" for row in rows)
    replays = sum(row["replays"] for row in rows)
    summary = {
        "strategy": getattr(planner, "name", "custom") if planner is not None else strategy,
        "budget": budget, "cases": len(rows), "controls": len(controls),
        "false_alarms": sum(r["status"] == "regression" for r in controls),
        "statuses_correct": sum(r["status_correct"] for r in rows),
        "localized": sum(r["localized"] for r in rows),
        "recoverable": sum(r["recoverable"] for r in rows),
        "recovered": verified, "replays": replays,
        "recoveries_per_replay": round(verified / replays, 4) if replays else None,
        "pipeline_runs": sum(r["pipeline_runs"] for r in rows),
        "planner_calls": sum(r["planner_calls"] for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)), "rows": rows,
    }
    if isinstance(getattr(planner, "model", None), str):
        summary["planner_model"] = planner.model
    return summary


def benchmark(budget: int = 3, planner=None) -> list[dict]:
    if type(budget) is not int or not 0 <= budget <= MAX_REPLAYS:
        raise ValueError(f"budget must be an integer between 0 and {MAX_REPLAYS}")
    cases = examples()
    results = [
        evaluate(cases, "guided", budget),
        evaluate(cases, "ordered", budget),
        evaluate(cases, "learned", budget),
        evaluate(cases, "exhaustive", None),
    ]
    if planner is not None:
        results.append(evaluate(cases, "guided", budget, planner))
    return results
