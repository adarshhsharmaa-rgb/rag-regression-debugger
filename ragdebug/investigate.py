"""The planner proposes an experiment. Only a replay and its independent check can verify it."""

from collections.abc import Callable
from copy import deepcopy
from itertools import combinations

from .pipeline import STAGES, run, validate_pipeline
from .learned import learned

STRATEGIES = ("guided", "ordered", "learned", "exhaustive")
MAX_REPLAYS = 2 ** len(STAGES) - 1


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _check(trace: dict, expected: dict) -> dict:
    answer_ok = _normalize(trace["answer"]) == _normalize(expected["answer"])
    source_ok = trace["citation"] == expected["citation"]
    if trace["citation"] is not None and "ranked" in trace:
        source_ok &= any(c["doc_id"] == trace["citation"] for c in trace["ranked"])
    return {"answer_ok": answer_ok, "citation_ok": source_ok, "passed": answer_ok and source_ok}


def validate_case(case: dict, *, validate_snapshot: Callable = validate_pipeline) -> None:
    if not isinstance(case, dict):
        raise ValueError("An investigation must be a JSON object")
    for key, limit in (("question", 2048), ("title", 256), ("id", 128)):
        if key != "question" and key not in case:
            continue
        value = case.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"{key} must be nonblank and at most {limit} characters")
    expected = case.get("expected")
    if not isinstance(expected, dict):
        raise ValueError("Provide expected answers and citations for both releases")
    for release in ("baseline", "candidate"):
        snapshot = case.get(release)
        if not isinstance(snapshot, dict) or set(snapshot) != set(STAGES):
            raise ValueError(f"{release} must contain exactly {', '.join(STAGES)}")
        validate_snapshot(snapshot if validate_snapshot is validate_pipeline else deepcopy(snapshot))
        check = expected.get(release)
        if not isinstance(check, dict) or set(check) != {"answer", "citation"}:
            raise ValueError(f"expected.{release} must contain answer and citation")
        answer, source = check["answer"], check["citation"]
        if not isinstance(answer, str) or len(answer) > 50_000:
            raise ValueError(f"Invalid expected.{release}.answer")
        if answer == "" and source is None:
            continue  # Explicit abstention
        if not answer.strip() or not isinstance(source, str) or not source.strip() or len(source) > 128:
            raise ValueError(f"Provide an answer and source ID for {release}, or an empty answer and null citation")
    # A safe overlap on a short snapshot can expand the other corpus dramatically.
    if validate_snapshot is validate_pipeline:
        for left, right in (("baseline", "candidate"), ("candidate", "baseline")):
            validate_pipeline({**case[left], "chunking": case[right]["chunking"]})


def _execute(runner, question, snapshot):
    trace = runner(question, deepcopy(snapshot))
    if not isinstance(trace, dict) or not isinstance(trace.get("answer"), str) or "citation" not in trace:
        raise ValueError("Runner must return a trace with answer and citation")
    if trace["citation"] is not None and not isinstance(trace["citation"], str):
        raise ValueError("Citation must be a document ID or null")
    for field in ("chunks", "retrieved", "ranked"):
        if not isinstance(trace.get(field), list) or any(
            not isinstance(chunk, dict) or not all(
                isinstance(chunk.get(key), str) for key in ("id", "title", "text", "doc_id")
            ) for chunk in trace[field]
        ):
            raise ValueError(f"Runner must return {field} with id, doc_id, title and text for each passage")
    # Adapters can reuse a mutable log buffer. Freeze each observation before
    # the next call overwrites the evidence from another release.
    return trace if runner is run else deepcopy(trace)


def _evidence(before: dict, after: dict) -> tuple[list[str], list[str]]:
    """Order hypotheses using only observable differences, never gold answers."""
    def signature(trace, key):
        return [(c["id"], c["doc_id"], c["title"], c["text"]) for c in trace[key]]

    hints, notes = [], []
    if signature(before, "ranked") == signature(after, "ranked"):
        hints.append("generation")
        notes.append("The generator received the same passages in the same order.")
    if signature(before, "retrieved") == signature(after, "retrieved"):
        hints.append("reranking")
        notes.append("Both releases retrieved the same passages in the same order.")
    elif before["citation"] and any(c["doc_id"] == before["citation"] for c in after["retrieved"]):
        if not any(c["doc_id"] == before["citation"] for c in after["ranked"]):
            hints.append("reranking")
            notes.append("The previous source was retrieved but dropped from the final context.")
    if before["citation"]:
        def passages(trace):
            return [c["text"] for c in trace["chunks"] if c["doc_id"] == before["citation"]]

        if not passages(after):
            hints.append("corpus")
            notes.append("The previous source is missing from the new index.")
        elif passages(before) != passages(after):
            hints.extend(("chunking", "corpus"))
            notes.append("The previous source has different text or chunk boundaries.")
    if signature(before, "retrieved") != signature(after, "retrieved"):
        hints.extend(("retrieval", "embedding"))
        notes.append("The retrieved passages or their order changed.")
    return list(dict.fromkeys(hints + list(STAGES))), notes


def _choose(choices, priority, history, previous):
    # Favor combinations that include an earlier partial recovery (citation or text).
    partial = {
        stage for row in history for stage in row["stages"]
        if (row["citation"] == previous["citation"] and row["citation"] is not None)
        or (row["answer"] == previous["answer"] and row["answer"])
    }
    return min(choices, key=lambda group: (
        -len(partial.intersection(group)), sum(priority.index(stage) for stage in group)
    ))


def diagnose(
    case: dict,
    *,
    budget: int | None = None,
    strategy: str = "guided",
    planner: Callable | None = None,
    runner: Callable = run,
    validate_snapshot: Callable = validate_pipeline,
) -> dict:
    """Find minimum-cardinality rollbacks, always evaluated against the current key.

    The two reference runs do not consume the intervention budget. Bounded
    strategies stop on first success. Exhaustive search records ties.
    """
    validate_case(case, validate_snapshot=validate_snapshot)
    if strategy not in STRATEGIES or (planner is not None and strategy != "guided"):
        raise ValueError("Choose guided, ordered, learned or exhaustive. A custom planner requires guided search.")
    if strategy == "learned":
        planner = learned
    if budget is None:
        budget = MAX_REPLAYS if strategy == "exhaustive" else 3
    if type(budget) is not int or not 0 <= budget <= MAX_REPLAYS:
        raise ValueError(f"budget must be an integer between 0 and {MAX_REPLAYS}")

    question, expected = case["question"], case["expected"]
    baseline, candidate = case["baseline"], case["candidate"]
    changed = [key for key in STAGES if baseline[key] != candidate[key]]
    old = _execute(runner, question, baseline)
    new = _execute(runner, question, candidate)
    old_check = _check(old, expected["baseline"])
    new_check = _check(new, expected["candidate"])
    if not old_check["passed"]:
        status = "invalid_baseline"
    elif not new_check["passed"]:
        status = "regression"
    elif not _check(expected["baseline"], expected["candidate"])["passed"]:
        status = "updated"
    else:
        status = "healthy"

    priority, notes = _evidence(old, new)
    history, checks, repairs = [], [], []
    restored = None
    pending = [
        group for size in range(1, len(changed) + 1)
        for group in combinations(changed, size)
    ] if status == "regression" else []
    possible = len(pending)
    planner_calls = 0
    while pending and len(history) < budget:
        choices = [group for group in pending if len(group) == len(pending[0])]
        if planner is not None and len(choices) > 1:
            planner_calls += 1
            group = planner(
                question=question, baseline=deepcopy(old), candidate=deepcopy(new),
                choices=choices.copy(), history=deepcopy(history),
            )
            if group not in choices:
                raise ValueError("Planner returned a rollback outside the current choice set")
        elif strategy == "guided":
            group = _choose(choices, priority, history, old)
        else:
            group = choices[0]
        pending.remove(group)
        trial = {**candidate, **{stage: baseline[stage] for stage in group}}
        if validate_snapshot is not validate_pipeline:
            validate_snapshot(deepcopy(trial))
        trace = _execute(runner, question, trial)
        verdict = _check(trace, expected["candidate"])
        # Keep component grades for the report. Planners only see the joint
        # verdict, so they cannot probe the answer key one field at a time.
        checks.append(verdict)
        history.append({
            "stages": list(group), "answer": trace["answer"],
            "citation": trace["citation"], "passed": verdict["passed"],
        })
        if verdict["passed"]:
            if restored is None:
                restored = trace
            if not repairs or len(group) == len(repairs[0]):
                repairs.append(list(group))
            if strategy != "exhaustive":
                break

    if status != "regression":
        outcome = "skipped"
    elif repairs:
        outcome = "recovered"
    elif pending:
        outcome = "budget_exhausted"
    else:
        outcome = "unresolved"

    return {
        "id": case.get("id", "custom"), "title": case.get("title", "Custom investigation"),
        "question": question, "expected": deepcopy(expected), "status": status, "outcome": outcome,
        "strategy": getattr(planner, "name", "custom") if planner is not None else strategy,
        "changed": changed, "observations": notes,
        "baseline": {**old, **old_check}, "candidate": {**new, **new_check},
        "restored": restored, "repairs": repairs,
        "history": [row | check for row, check in zip(history, checks, strict=True)],
        "budget": budget, "possible": possible, "replays": len(history),
        "planner_calls": planner_calls, "pipeline_runs": 2 + len(history),
        "search_complete": not pending,
        "minimum_sets_complete": not pending or bool(repairs and len(pending[0]) > len(repairs[0])),
    }


def repair(case: dict, *, choice: int = 1) -> dict:
    """Return an independently rechecked copy of a built-in format case."""
    findings = diagnose(case, strategy="exhaustive")
    if not findings["repairs"]:
        raise ValueError(f"No verified repair for this case ({findings['outcome']})")
    if type(choice) is not int or not 1 <= choice <= len(findings["repairs"]):
        raise ValueError(f"Choose a repair from 1 to {len(findings['repairs'])}")
    fixed = deepcopy({k: v for k, v in case.items() if k != "truth"})
    for stage in findings["repairs"][choice - 1]:
        fixed["candidate"][stage] = deepcopy(case["baseline"][stage])
    if diagnose(fixed, budget=0)["status"] not in ("healthy", "updated"):
        raise RuntimeError("Repair did not reproduce on the new snapshot")
    return fixed
