"""Command-line interface. JSON output is suitable for storing or diffing in CI."""

import argparse
import json
import sys
from pathlib import Path

from .benchmark import benchmark
from .examples import examples
from .investigate import STRATEGIES, repair
from .ollama import OllamaPlanner, investigate
from .suite import compare as compare_suite, load_suite


def _case(source: str, *, builtin_only: bool = False) -> dict:
    for item in examples():
        if item["id"] == source:
            return {k: v for k, v in item.items() if k != "truth"}
    if builtin_only:
        raise ValueError(f"Unknown example {source!r}. Run 'ragdebug list' for available IDs.")
    raw = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8-sig")
    return json.loads(raw.removeprefix("\ufeff"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragdebug", description="Replay and diagnose RAG regressions.")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="open the dashboard server on 127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--ollama", metavar="MODEL", help="enable this local model as an optional planner and generator")
    serve.add_argument("--suite", type=Path, metavar="MANIFEST", help="inspect this release suite in the dashboard")
    commands.add_parser("list", help="show built-in investigations")
    export = commands.add_parser("export", help="print an editable example as JSON")
    export.add_argument("id", nargs="?", default="pro-restore")
    fix = commands.add_parser("repair", help="print a verified, repaired copy as JSON")
    fix.add_argument("source", help="example ID, JSON path or - for stdin")
    fix.add_argument("--choice", type=int, default=1, help="1-based index from exhaustive diagnosis")
    suite = commands.add_parser("suite", help="compare two Markdown or text folders and check rollback side effects")
    suite.add_argument("manifest", type=Path)
    suite.add_argument("--budget", type=int, help="replay limit per question")
    suite.add_argument("--strategy", choices=STRATEGIES, default="guided")
    output = suite.add_mutually_exclusive_group()
    output.add_argument("--extract", metavar="ID", help="export one case for the dashboard")
    output.add_argument("--json", action="store_true")
    suite.add_argument("--check", action="store_true", help="exit 1 for any failing release check")
    audit = commands.add_parser("diagnose", help="compare two releases and try targeted rollbacks")
    audit.add_argument("source", nargs="?", default="pro-restore", help="example ID, JSON path or - for stdin")
    audit.add_argument("--strategy", choices=STRATEGIES, default="guided")
    audit.add_argument("--generator", metavar="MODEL", help="ask a local Ollama model to answer from ranked passages")
    audit.add_argument("--check", action="store_true", help="exit 1 for a regression or invalid baseline")
    compare = commands.add_parser("benchmark", help="compare search policies on all examples")
    for cmd in (audit, compare):
        cmd.add_argument("--budget", type=int, help="replay limit (default 3, exhaustive benchmark always runs in full)")
        cmd.add_argument("--json", action="store_true", help="print full machine-readable results")
        cmd.add_argument("--ollama", metavar="MODEL", help="prioritize guided replays with a local Ollama model")
    return parser


def _report(data: dict) -> None:
    print(f"{data['title']}  [{data['status']}]")
    print(data["question"])
    for label in ("baseline", "candidate", "restored"):
        trace = data[label]
        if trace is not None:
            print(f"{label:10} {trace['answer'] or '(abstained)'}  [{trace['citation'] or '-'}]")
    for note in data["observations"]:
        print(f"  {note}")
    for i, trial in enumerate(data["history"], 1):
        failed = [key for key in ("answer", "citation") if not trial[key + "_ok"]]
        result = "FAIL (" + " and ".join(failed) + ")" if failed else "PASS"
        print(f"  {i}. {result}  {', '.join(trial['stages'])}  ->  {trial['answer'] or '(abstained)'}"
              f"  [{trial['citation'] or '-'}]")
    noun = "replay" if data["replays"] == 1 else "replays"
    print(f"{data['outcome']} | {data['replays']} {noun} | Planner calls: {data['planner_calls']}"
          f" | Generation calls: {data.get('generator_calls', 0)}")
    if data["repairs"]:
        print("Minimum rollback sets:", " or ".join(" + ".join(group) for group in data["repairs"]))
        if not data["minimum_sets_complete"]:
            print("Other rollbacks of the same size remain untested.")


def _table(results: list[dict]) -> None:
    print("Policy       Localized   False alarms   Replays   Pipeline runs   Model calls")
    for row in results:
        hits = f"{row['localized']}/{row['recoverable']}"
        alarms = f"{row['false_alarms']}/{row['controls']}"
        print(f"{row['strategy']:12} {hits:11} {alarms:14} {row['replays']:7}"
              f" {row['pipeline_runs']:15} {row['planner_calls']:13}")


def _suite(args) -> int:
    if args.extract is not None:
        if args.check:
            raise ValueError("Use --check on the whole suite or extract one case")
        for case in load_suite(args.manifest):
            if case["id"] == args.extract:
                print(json.dumps(case, indent=2))
                return 0
        raise ValueError(f"Unknown check {args.extract!r}")
    result = compare_suite(args.manifest, strategy=args.strategy, budget=args.budget)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for row in result["checks"]:
            print(f"{row['id']:26} {row['status']:18} {row['outcome']}")
        for impact in result["impact"]:
            stages = [impact["document"] if key == "corpus" and impact["document"] else key
                      for key in impact["stages"]]
            print(f"\nRestore {' + '.join(stages)}")
            if "infeasible" in impact:
                print("  Skipped:", impact["infeasible"])
                continue
            print("  Fixed:", ", ".join(impact["fixed"]) or "none")
            print("  Newly broken:", ", ".join(impact["broken"]) or "none")
            print("  All checks pass:", "yes" if impact["all_checks_pass"] else "no")
        print(f"\nDiagnostic replays: {result['replays']} | Impact checks: {result['impact_checks']}")
        print(f"Total pipeline runs: {result['pipeline_runs']} | Planner calls: {result['planner_calls']}")
    return int(args.check and not result["passed"])


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command in (None, "serve"):
            from .web import serve
            serve(getattr(args, "port", 8765), ollama=getattr(args, "ollama", None),
                  suite=getattr(args, "suite", None))
        elif args.command == "list":
            for item in examples():
                print(f"{item['id']:28} {item['title']}")
        elif args.command == "export":
            print(json.dumps(_case(args.id, builtin_only=True), indent=2))
        elif args.command == "repair":
            print(json.dumps(repair(_case(args.source), choice=args.choice), indent=2))
        elif args.command == "suite":
            return _suite(args)
        else:
            planner = OllamaPlanner(args.ollama) if args.ollama else None
            if args.command == "benchmark":
                results = benchmark(args.budget if args.budget is not None else 3, planner)
                if args.json:
                    print(json.dumps(results, indent=2))
                else:
                    _table(results)
            else:
                result = investigate(_case(args.source), budget=args.budget, strategy=args.strategy,
                                     planner=planner, generator_model=args.generator)
                if args.json:
                    print(json.dumps(result, indent=2))
                else:
                    _report(result)
                if args.check and result["status"] in ("regression", "invalid_baseline"):
                    return 1
    except (ValueError, OSError, RuntimeError, RecursionError, OverflowError) as exc:
        print(f"ragdebug: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
