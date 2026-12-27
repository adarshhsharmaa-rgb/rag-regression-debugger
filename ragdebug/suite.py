"""Evaluate releases against a shared set of questions and check rollback side effects."""

import json
from copy import deepcopy
from pathlib import Path

from .investigate import diagnose, validate_case
from .pipeline import STAGES


_DEFAULTS = {
    "chunking": {"size": 80, "overlap": 10},
    "embedding": {"mode": "concept"},
    "retrieval": {"mode": "hybrid", "k": 5},
    "reranking": {"mode": "relevance", "keep": 1},
    "generation": {"mode": "first"},
}


def _read_documents(root: Path, directory: str) -> list[dict]:
    if not isinstance(directory, str) or not directory or Path(directory).anchor:
        raise ValueError("documents must be a relative directory")
    folder = (root / directory).resolve(strict=True)
    if not folder.is_dir() or not folder.is_relative_to(root):
        raise ValueError("Document directory must be inside the suite directory")
    documents = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.suffix.lower() not in (".md", ".txt") or any(s.startswith(".") for s in relative.parts):
            continue
        if not path.resolve().is_relative_to(folder) or not path.is_file():
            raise ValueError(f"Expected a regular document within the snapshot: {relative}")
        if len(documents) >= 200 or path.stat().st_size > 200_000:
            raise ValueError("Too many or oversized documents in release")
        title = path.stem.replace("-", " ").replace("_", " ")
        text = path.read_text(encoding="utf-8-sig").strip()
        if path.suffix.lower() == ".md" and text.startswith("# "):
            heading, _, text = text.partition("\n")
            title = heading[2:].strip()
        documents.append({"id": relative.as_posix(), "title": title, "text": text.strip()})
    if not documents:
        raise ValueError(f"No .md or .txt documents found in {directory}")
    return sorted(documents, key=lambda doc: doc["id"])


def load_suite(path: Path) -> list[dict]:
    """Resolve both snapshots from disk once. The web server never loads paths."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) != {"baseline", "candidate", "checks"}:
        raise ValueError("Suite must contain baseline, candidate and checks")
    releases = {}
    for name in ("baseline", "candidate"):
        spec = data[name]
        if not isinstance(spec, dict) or "documents" not in spec or set(spec) - {"documents", *_DEFAULTS}:
            raise ValueError(f"{name} requires documents and optional stage overrides")
        releases[name] = {
            "corpus": _read_documents(path.resolve().parent, spec["documents"]),
            **{stage: spec.get(stage, fallback) for stage, fallback in _DEFAULTS.items()},
        }
    if not isinstance(data["checks"], list) or not 1 <= len(data["checks"]) <= 500:
        raise ValueError("Provide between 1 and 500 checks")
    cases, ids = [], set()
    for check in data["checks"]:
        if (not isinstance(check, dict) or not isinstance(check.get("id"), str)
                or set(check) - {"id", "title", "question", "expected"}):
            raise ValueError("Each check needs an id, question and release expectations")
        if check["id"] in ids:
            raise ValueError(f"Duplicate check ID: {check['id']}")
        case = {**check, **{name: deepcopy(snapshot) for name, snapshot in releases.items()}}
        validate_case(case)
        ids.add(case["id"])
        cases.append(case)
    return cases


def _impact(cases, rows, group, document=None):
    first = cases[0]
    trial = {**first["candidate"], **{stage: first["baseline"][stage] for stage in group}}
    if document:
        previous = {d["id"]: d for d in first["baseline"]["corpus"]}
        current = {d["id"]: d for d in first["candidate"]["corpus"]}
        current[document] = previous[document]
        trial["corpus"] = [current[k] for k in sorted(current)]
        try:
            validate_case({**first, "candidate": trial})
        except ValueError as error:
            # A single restored page can exceed limits even if both entire
            # releases were valid. Preserve all earlier suite results.
            return {
                "stages": list(group), "document": document, "infeasible": str(error),
                "fixed": [], "broken": [], "still_failing": None, "all_checks_pass": False,
            }
    gained, lost, failing = [], [], []
    for case, row in zip(cases, rows):
        result = diagnose({**case, "candidate": trial}, budget=0)
        if not result["candidate"]["passed"]:
            failing.append(row["id"])
            if row["candidate_passed"]:
                lost.append(row["id"])
        elif not row["candidate_passed"]:
            gained.append(row["id"])
    return {
        "stages": list(group), "document": document, "fixed": gained,
        "broken": lost, "still_failing": failing,
        "all_checks_pass": not failing and not any(r["status"] == "invalid_baseline" for r in rows),
    }


def compare(path: Path, *, strategy="guided", budget=None, include_inputs=False) -> dict:
    """Test each discovered repair against every check, including valid updates."""
    cases = load_suite(path)
    rows, interventions = [], set()
    for case in cases:
        result = diagnose(case, strategy=strategy, budget=budget)
        rows.append({key: result[key] for key in (
            "id", "question", "status", "outcome", "repairs", "replays", "minimum_sets_complete",
            "planner_calls", "pipeline_runs"
        )} | {"candidate_passed": result["candidate"]["passed"]})
        interventions.update(map(tuple, result["repairs"]))

    impacts = []
    old = {d["id"]: d for d in cases[0]["baseline"]["corpus"]}
    new = {d["id"]: d for d in cases[0]["candidate"]["corpus"]}
    for group in sorted(interventions, key=lambda g: (len(g), tuple(map(STAGES.index, g)))):
        impact = _impact(cases, rows, group)
        impacts.append(impact)
        if "corpus" in group:
            # Narrow only to changed baseline sources behind the recovered checks.
            # Each smaller proposal must independently pass the full release suite.
            sources = {c["expected"]["baseline"]["citation"] for c in cases if c["id"] in impact["fixed"]}
            for doc in sorted(s for s in sources if s in old and old[s] != new.get(s)):
                impacts.append(_impact(cases, rows, group, doc))
    impact_checks = len(cases) * sum("infeasible" not in item for item in impacts)
    report = {
        "checks": rows, "impact": impacts, "replays": sum(r["replays"] for r in rows),
        "impact_checks": impact_checks,
        "pipeline_runs": sum(r["pipeline_runs"] for r in rows) + 2 * impact_checks,
        "planner_calls": sum(r["planner_calls"] for r in rows),
        "passed": all(row["status"] in ("healthy", "updated") for row in rows),
    }
    if include_inputs:
        # Share each release once. A viewer can reconstruct every check without
        # reopening a path or sending hundreds of copies of the same corpus.
        report["inputs"] = {
            "baseline": cases[0]["baseline"], "candidate": cases[0]["candidate"],
            "checks": [{k: v for k, v in case.items() if k not in ("baseline", "candidate")}
                       for case in cases],
        }
    return report
