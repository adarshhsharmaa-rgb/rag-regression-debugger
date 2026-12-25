# RAG Regression Debugger

Given a passing release and a failing release, which *smallest set of changes* restores the answer **and** its supporting source under the current requirements?

## Build order

1. **Replay two snapshots.** Store the question, both releases' documents and stage settings, and independent answer and citation checks. Trace chunk boundaries, retrieval scores, context order and final output. Start with a deterministic CPU pipeline.
2. **Isolate regressions.** Distinguish expected updates, unchanged behavior and bad baselines. On a regression, swap back changed stages, rebuild downstream results and grade against today's answer key. Test individual changes before combinations. Report ties and incomplete searches.
3. **Spend a replay budget.** Compare an evidence-guided search to exhaustive replay. Let a local model choose among available experiments while keeping execution and scoring in Python. Keep gold labels and fault annotations out of the planner.
4. **Make investigations inspectable.** Provide a CLI, a local browser view and a JSON format. Show the evidence before and after a repair, the exact stages tested, replay counts and remaining uncertainty. Support custom inputs.
5. **Measure the trade-offs.** Use 40 controlled examples including healthy runs, valid updates, single faults, interacting changes and cases where rollback cannot help. Measure verified recoveries, localization, false alarms and actual work. Publish repeatable commands and tests.

## What counts as evidence

For example, two retrieval pipelines may both find the Pro and Free restore guides. If a ranking change makes the Free guide appear first, the answer can drop from 30 to 7 days. Restoring the old reranker should recover the 30-day answer *and* the Pro citation. If the Pro policy itself changed to 7 days, the current check should accept 7 days with the Pro citation.

A verified repair is sufficient for this input. It need not be the only cause, and rolling back a corpus can invalidate other questions. Keep experiments local and never change a live deployment.
