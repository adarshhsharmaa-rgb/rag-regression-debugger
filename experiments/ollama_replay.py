"""Compare real generation calls, using exhaustive replay as the reference."""

import argparse
import csv
import json
import sys
from collections import Counter

from ragdebug.examples import examples
from ragdebug.investigate import MAX_REPLAYS
from ragdebug.ollama import OllamaPlanner, investigate


def _observations(report):
    """Pair identical interventions across searches, including the two release runs."""
    def output(row):
        return row["answer"], row["citation"], row["passed"]

    return {
        "baseline": output(report["baseline"]),
        "candidate": output(report["candidate"]),
        **{tuple(row["stages"]): output(row) for row in report["history"]},
    }


def compare_case(case, model, budget, include_planner=False):
    # Ground truth for the extractive generator need not hold for an LLM.
    # Run every policy independently, with no memoization across experiments.
    clean = {k: v for k, v in case.items() if k != "truth"}
    reference = investigate(clean, strategy="exhaustive", generator_model=model)
    observations = _observations(reference)
    minimum = reference["repairs"]
    results = {}
    policies = ["exhaustive", "ordered", "guided", "learned"]
    if include_planner:
        policies.append("ollama")
    for name in policies:
        if name == "exhaustive":
            report = reference
        else:
            planner = OllamaPlanner(model) if name == "ollama" else None
            report = investigate(
                clean, strategy="guided" if planner else name, planner=planner,
                generator_model=model, budget=budget,
            )
        observed = _observations(report)
        consistent = all(observations.get(key) == value for key, value in observed.items())
        recovered = report["repairs"]
        results[name] = {
            "status": report["status"], "outcome": report["outcome"],
            "consistent": consistent,
            "matches_minimum": bool(recovered) and all(group in minimum for group in recovered),
            "repairs": recovered,
            "replays": report["replays"],
            "pipeline_runs": report["pipeline_runs"],
            "generator_calls": report["generator_calls"],
            "planner_calls": report["planner_calls"],
            "llm_calls": report["generator_calls"] + (report["planner_calls"] if name == "ollama" else 0),
        }
    return {
        "id": case["id"], "consistent": all(r["consistent"] for r in results.values()),
        "repairable": bool(minimum), "results": results,
    }


def summarize(rows):
    """Keep costs from every run, even if repeat calls disagree."""
    if not rows:
        raise ValueError("Select at least one case")
    stable = [row for row in rows if row["consistent"]]
    totals = {}
    for name in rows[0]["results"]:
        runs = [row["results"][name] for row in rows]
        totals[name] = {
            "statuses": dict(Counter(r["status"] for r in runs)),
            "outcomes": dict(Counter(r["outcome"] for r in runs)),
            "matched_on_consistent_cases": sum(row["results"][name]["matches_minimum"] for row in stable),
            "llm_calls_on_consistent_cases": sum(row["results"][name]["llm_calls"] for row in stable),
            **{field: sum(r[field] for r in runs)
               for field in ("replays", "pipeline_runs", "generator_calls", "planner_calls", "llm_calls")},
        }
    return {
        "cases": len(rows), "consistent_cases": len(stable),
        "inconsistent_ids": [row["id"] for row in rows if not row["consistent"]],
        "repairable_on_consistent_cases": sum(row["repairable"] for row in stable),
        "policies": totals,
    }


def write_csv(rows, stream):
    """One record per case and search policy. Preserve all runs, including disagreements."""
    fields = ("status", "outcome", "matches_minimum", "replays", "pipeline_runs",
              "generator_calls", "planner_calls", "llm_calls")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["case", "consistent_case", "repairable", "strategy", *fields, "repairs"])
    for row in rows:
        for strategy, run in row["results"].items():
            repairs = " | ".join(" + ".join(stages) for stages in run["repairs"])
            writer.writerow([row["id"], row["consistent"], row["repairable"], strategy,
                             *(run[field] for field in fields), repairs])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="installed local Ollama model")
    parser.add_argument("--case", help="run one example ID instead of all 40")
    parser.add_argument("--budget", type=int, default=5, help="interventions per bounded search")
    parser.add_argument("--include-planner", action="store_true", help="also try the LLM as planner")
    parser.add_argument("--csv", action="store_true", help="write per-case CSV instead of the JSON report")
    args = parser.parse_args(argv)
    selected = [item for item in examples() if args.case is None or item["id"] == args.case]
    if not selected:
        parser.error("Unknown case ID")
    if not 0 <= args.budget <= MAX_REPLAYS:
        parser.error(f"Budget must be between 0 and {MAX_REPLAYS}")
    rows = []
    for i, case in enumerate(selected, 1):
        print(f"{i}/{len(selected)}  {case['id']}", file=sys.stderr, flush=True)
        try:
            rows.append(compare_case(case, args.model, args.budget, args.include_planner))
        except (ValueError, RuntimeError) as exc:
            parser.exit(2, f"Experiment stopped on {case['id']}. {exc}\n")
    if args.csv:
        write_csv(rows, sys.stdout)
    else:
        print(json.dumps({"model": args.model, "budget": args.budget, "summary": summarize(rows), "rows": rows},
                         indent=2))


if __name__ == "__main__":
    main()
