# Integrating the debugger

## One question

Export an editable example from the repository root.

```sh
python -m ragdebug export pro-restore > case.json
python -m ragdebug diagnose case.json --strategy learned --budget 5 --json
python -m ragdebug repair case.json > repaired.json
python -m ragdebug diagnose repaired.json --check
```

Use UTF-8 for JSON and text files. In Windows PowerShell 5.1, use `python -m ragdebug export pro-restore | Set-Content -Encoding utf8 case.json`. The dashboard also accepts a saved case or its own exported report.

A case contains the question, two complete snapshots called `baseline` and `candidate`, and an `expected` object with a check for each release. Optional `id` and `title` fields help identify reports. The expected citation is the document ID. To require abstention, use an empty answer and a null citation.

```json
{
  "baseline": {"answer": "The SDK requires Python 3.10 or later.", "citation": "requirements.md"},
  "candidate": {"answer": "The SDK requires Python 3.11 or later.", "citation": "requirements.md"}
}
```

### Reference snapshot settings

| Stage | Fields | Behavior |
| --- | --- | --- |
| `corpus` | List of objects with `id`, `title` and `text` | Unique source IDs. Up to 200 documents and 50,000 combined title and text characters per release. |
| `chunking` | `size` and `overlap` | Windows of 1–1,024 whitespace-delimited words. Overlap starts at zero and must be smaller than the size. |
| `embedding` | `mode` | `literal` counts tokens. `concept` merges selected synonyms before computing cosine similarity. |
| `retrieval` | `mode` and `k` | `bm25`, `vector` or `hybrid`. Top 1–50 passages. Hybrid sums reciprocal ranks with offset 60. |
| `reranking` | `mode` and `keep` | `relevance` favors literal title overlap. `passthrough` preserves order and `reverse` inverts it. Keep 1–50 passages. |
| `generation` | `mode` | `first` or `last` chooses the passage whose first sentence is returned. An empty context results in abstention. |

The reference runner rebuilds the index for every intervention. It rejects expansions above 4,096 chunks, 100,000 words or 1.5 million characters. The dashboard opens local reports up to 64 MB and extracts the case in the browser. The HTTP endpoint limits request bodies to 2 MB.

## Two folders and a test suite

Copy [the demo directory](../demo/handbook). A manifest uses relative document folders beneath its own directory. Both releases start with word windows of 80 and overlap 10, concept vectors, hybrid retrieval at five, relevance reranking keeping one, and first-passage generation. Override any full stage object in either release.

```json
{
  "baseline": {"documents": "v1"},
  "candidate": {
    "documents": "v2",
    "retrieval": {"mode": "bm25", "k": 2}
  },
  "checks": [
    {
      "id": "python-version",
      "question": "What Python version is required?",
      "expected": {
        "baseline": {"answer": "The SDK requires Python 3.10 or later.", "citation": "requirements.md"},
        "candidate": {"answer": "The SDK requires Python 3.11 or later.", "citation": "requirements.md"}
      }
    }
  ]
}
```

The loader reads UTF-8 `.md` and `.txt` files recursively. A leading Markdown `# Title` becomes the document title and is removed from the body. Otherwise the title comes from the filename. The source ID is the relative path with forward slashes. Hidden paths are skipped. Use 1–500 checks with unique IDs.

```sh
python -m ragdebug suite demo/handbook/suite.json --strategy learned --budget 5
python -m ragdebug suite demo/handbook/suite.json --extract production-retention > case.json
python -m ragdebug suite demo/handbook/suite.json --check --json
```

The last command intentionally exits 1 for the demo. The current release still fails one check, even when the debugger can propose a successful repair. Each impact check reruns the baseline and proposed release. These extra runs are reported separately from the diagnostic budget. Page-level refinement tries individual changed or missing baseline pages cited by recovered checks. It does not enumerate arbitrary combinations of pages.

Run `python -m ragdebug serve --suite demo/handbook/suite.json` and open [Release](http://127.0.0.1:8765/#release) to inspect the comparison in the browser. Select a proposal to see which questions it fixes or breaks. Opening a question takes you to the original snapshots in **Investigate**. The release summary uses guided search with three replays per question and deterministic answers. The demo uses nine diagnostic pipeline runs and sixteen additional runs across eight impact checks.

The server reads the specified suite once at startup and makes the two document snapshots and checks available to local clients. Restart the server to load changed files. Exporting the **Release** view downloads the summary without the full document snapshots. Exporting an individual investigation includes its documents.

## Reading results and setting a CI gate

- `healthy` and `updated` mean both releases passed their own checks. `invalid_baseline` means the reference failed. `regression` means only the candidate failed.
- `recovered` identifies at least one successful rollback. `budget_exhausted` means some eligible trials were never executed. `unresolved` means none of the available changes recovered the result. `skipped` means diagnosis was unnecessary or lacked a valid reference.
- `minimum_sets_complete` indicates whether other repairs of the same minimum size could remain. `search_complete` covers all combinations including larger sets. At most 63 nonempty combinations exist across the six stages.
- Every entry in `history` includes the stages tested, returned answer and citation, and separate `answer_ok`, `citation_ok` and `passed` checks. A correct answer with an unrelated source fails.
- `repair` runs exhaustive search with deterministic extraction and emits a new case to standard output. Use `--choice 2` for the second tied minimum in exhaustive ordering. This command verifies one question only. Test a proposed change against other release checks before applying it.
- `diagnose --check` and `suite --check` return 0 when the release passes, 1 on a failed check, and 2 for bad inputs or execution errors. Without `--check` a completed diagnosis returns 0 even when it found a regression.

## Connect an existing pipeline

Import `diagnose` and pass a trusted runner. Only Python callers can supply executable adapters. Your runner receives a question and a fresh copy of the stage settings, without expected answers. Keep versions and decoding settings stable across trials.

This runnable adapter uses named revisions. Replace the `run` call with your application's retrieval, reranking and generation code.

```python
from ragdebug import STAGES, diagnose, run
from ragdebug.examples import examples

sample = examples()[0]
versions = {"old": sample["baseline"], "new": sample["candidate"]}
case = {
    "question": sample["question"],
    "expected": sample["expected"],
    "baseline": {stage: "old" for stage in STAGES},
    "candidate": {
        stage: "new" if versions["old"][stage] != versions["new"][stage] else "old"
        for stage in STAGES
    },
}

def validate(snapshot):
    if any(value not in versions for value in snapshot.values()):
        raise ValueError("Unknown stage revision")

def replay(question, snapshot):
    config = {stage: versions[version][stage] for stage, version in snapshot.items()}
    return run(question, config)

report = diagnose(case, runner=replay, validate_snapshot=validate, budget=3)
assert report["repairs"] == [["reranking"]]
```

Each snapshot must still name all six stages. The validator checks custom stage values before execution. Return a dictionary with a string `answer`, a document ID or null `citation`, and three ordered lists named `chunks`, `retrieved` and `ranked`. Each passage needs string fields `id`, `doc_id`, `title` and `text`. Include numeric retrieval `score` values where available. `ranked` is the actual context given to the generator.

If your runner calls a paid API, budget for the two initial runs in addition to all interventions. Avoid returning secrets or grader metadata in traces. Use deterministic seeds and repeated measurements for stochastic models. The debugger checks each trial once.

## Optional local models

```sh
python -m ragdebug diagnose pro-restore --ollama qwen2.5-coder:7b --budget 3
python -m ragdebug diagnose pro-restore --generator qwen2.5-coder:7b --strategy learned
python -m ragdebug benchmark --ollama qwen2.5-coder:7b --budget 3
python -m ragdebug serve --ollama qwen2.5-coder:7b
```

Use an installed model served by Ollama at `127.0.0.1:11434`. The client rejects explicit cloud tags. Keep the server configured for local inference when handling private data. A malformed response, unavailable model or request timeout stops the run. Python runs and grades every trial.

- **Planner.** The `--ollama` option on `diagnose` and `benchmark` sends bounded question, answer and passage excerpts, previous trial results and an enumerated menu of eligible rollbacks. The model may select only one listed choice. There is no call when a choice is forced. Use the default guided strategy with this planner.
- **Generator.** The `--generator` option on `diagnose` sends the question and ranked passages on each run with nonempty context. The model is asked to quote one supporting sentence and cite a supplied passage by number. It can abstain with an empty answer and source zero. The JSON input is limited to 6,000 characters. Reduce `chunking.size` or `reranking.keep` if needed. The grader applies the same normalized answer and citation checks to the actual model output.
- **Both roles.** Supply both flags on `diagnose`. The JSON report records model tags, `generator_calls`, `planner_calls` and `pipeline_runs`. The neural ranker's planner calls count local forward passes. Empty context requires no generation call. The [paired experiment](ollama.md) repeats the searches independently to compare LLM usage.

With `serve --ollama MODEL`, select **Ollama planner** or turn on **Generate answers** in the dashboard. **Test repair** uses the active settings on a temporary copy. The server enables one model tag at startup and accepts one live job at a time. Normal dashboard startup, case loading and the offline benchmark require no model. Importing an exported report loads the original case and reruns it with the current controls.

## Local HTTP endpoints

Run `python -m ragdebug serve --port 8765`.

- `GET /api/options` returns the configured `ollama` tag or null and a `release` flag.
- `GET /api/release` returns the preloaded suite summary and shared inputs when the server was started with `--suite`. Otherwise it returns 404.
- `GET /api/cases` returns the editable example inputs without benchmark labels.
- `POST /api/diagnose` accepts JSON with `case` and optional `strategy`, `budget` and `generate`. Offline strategies are `guided`, `ordered`, `learned` and `exhaustive`. The `ollama` strategy and `"generate": true` each require a model enabled at startup.
- `GET /api/benchmark?budget=5` compares the four offline policies. Exhaustive evaluation always checks all eligible combinations.
- `POST /api/benchmark` with `{"budget": 5}` also runs the configured Ollama planner. Answer extraction stays deterministic across all policies.

Use the loopback development server on a trusted computer. It accepts JSON cases and provides no caller-supplied filesystem paths or general-purpose model proxy. Exported reports include the source documents. The benchmark uses fictional data.
