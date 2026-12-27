# RAG Regression Debugger

Find the smallest change that restores a failing answer and its citation. Compare two releases, replay selected parts of the old pipeline inside the new one, and test whether a proposed rollback breaks other questions.

**Try this example.** Both releases retrieve the Pro and Free restore guides. A new reranker promotes the Free guide, changing the answer from **30 days** to **7 days**. Restoring only the reranker recovers the Pro answer in one replay. The new retrieval limit and chunk settings stay in place.

## Run it locally

Use Python 3.11 or later from this checkout. The dashboard, retrieval engine, trained neural ranker and test suite work offline with the standard library. See the [setup guide](setup.md) for installation and local model options.

```sh
python -m ragdebug serve
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Select a case, click a stage to inspect the passages and try **Test repair**. This creates a temporary copy. **Edit case → Save JSON** saves a runnable input. **Export report** includes the full trace and original input. Reloading the tab clears custom cases.

For the **Release** view, start with `python -m ragdebug serve --suite demo/handbook/suite.json`. Compare the whole collection with a one-page rollback, then open a question to see the supporting passages.

To enable a local model, start the server with `python -m ragdebug serve --ollama qwen2.5-coder:7b`. Select **Ollama planner** to choose replays, or check **Generate answers** to run the model on the retrieved passages. Both controls start off. **Compare Ollama** runs the planner across the 40 built-in examples. The server accepts `--suite` and `--ollama` together.

For the installed `ragdebug` command, run `python -m pip install .` in a virtual environment. The following examples also work directly from the checkout.

| Try | Command |
| --- | --- |
| Find a single faulty stage | `python -m ragdebug diagnose pro-restore` |
| Use the local neural ranker | `python -m ragdebug diagnose sandbox-lifetime --strategy learned --budget 5` |
| Discover two equally small repairs | `python -m ragdebug diagnose queue-size --strategy exhaustive` |
| Confirm a legitimate update | `python -m ragdebug diagnose python-support --check` |
| See why no rollback works | `python -m ragdebug diagnose archive-price` |
| Save and retest a fixed input | `python -m ragdebug repair sync-period \| python -m ragdebug diagnose - --check` |
| List all examples | `python -m ragdebug list` |

## Check a real release boundary

The included [Atlas Build handbook](demo/handbook/suite.json) contains two Markdown snapshots, four questions and separate expected answers for each version. One page accidentally reduces artifact retention from 30 days to 3. Two other policies change intentionally.

```sh
python -m ragdebug suite demo/handbook/suite.json
```

| Proposed intervention | Retention | New timeout | New parallelism | Cache key |
| --- | --- | --- | --- | --- |
| Keep candidate | Fail | Pass | Pass | Pass |
| Restore the whole corpus | Pass | Fail | Fail | Pass |
| Restore only `artifact-retention.md` | Pass | Pass | Pass | Pass |

The debugger replays each proposed intervention across the entire suite. It leaves both source directories untouched. To use your own documents, copy the [manifest](demo/handbook/suite.json), point it to two local folders and edit the questions and release requirements. See [input formats and integration](docs/integration.md).

## How it investigates

1. **Establish the baseline.** Each release must match its own expected answer and cited document. A bad reference blocks diagnosis. A valid policy update needs no rollback.
2. **Form hypotheses.** Compare the corpus, chunks, embeddings, retrieval results, reranking and generation settings. Only changed stages are eligible.
3. **Choose a replay.** Guided search uses trace differences and previous outcomes. The neural policy ranks available changes with a small trained network. Fixed order is the simple baseline. An optional Ollama planner can choose from the same bounded menu.
4. **Verify the result.** Rebuild the trial from the candidate with selected baseline stages restored. Check it against the **current** release requirements. Try smaller groups first. Exhaustive search also records ties.
5. **Check for side effects.** In a document suite, retest each discovered repair against all questions. If a corpus rollback helps, also try restoring just the affected baseline page.

A repair is sufficient for the tested input. Multiple interventions may work. A budget limit means some alternatives remain untested. The tool never edits a deployment.

## Benchmark

```sh
python -m ragdebug benchmark --budget 5
python -m unittest discover -s tests -v
```

Measured on **40 synthetic release pairs** with 30 repairable regressions, two regressions that no available rollback can repair, four legitimate updates and four unchanged controls. Five interventions are allowed per case for the bounded policies. Exhaustive search has no additional cap.

| Policy | Minimum repairs found | False alarms | Replays | Total pipeline runs | Planner calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed order | 30/30 | 0/8 | 80 | 160 | 0 |
| Guided | 29/30 | 0/8 | 49 | 129 | 0 |
| Neural ranker | 30/30 | 0/8 | 49 | 129 | 41 |
| Exhaustive | 30/30 | 0/8 | 212 | 292 | 0 |

The neural ranker used **38.75% fewer intervention replays** than fixed order at the same recovery count. Both bounded strategies that found all 30 repairs stopped at the first verified fix. Exhaustive search also checked supersets and tied alternatives. Total runs include the 80 reference executions. The 41 neural calls are small local forward passes. These figures measure work on a controlled suite, without estimates of production latency or LLM savings.

The [training experiment](experiments/README.md) uses PyTorch and 1,582 interventions on 226 separate synthetic regressions. The ranker tied the guided rules at budgets one and three. Both training and evaluation use the same reference pipeline, so these results need validation on independent applications.

## Try a local LLM

Use an installed Ollama model and run `ollama list` to check its exact tag. Replace the tag below if yours differs.

```sh
python -m ragdebug diagnose pro-restore --generator qwen2.5-coder:7b --strategy learned
python -m ragdebug diagnose pro-restore --ollama qwen2.5-coder:7b --budget 3
python -m ragdebug benchmark --ollama qwen2.5-coder:7b --budget 5
```

The first command asks the model to answer each query. The second asks it to select a rollback from a constrained menu. Combine the flags on `diagnose` to use both roles with guided search. The benchmark keeps answer extraction fixed to isolate the cost of planning. The [live experiment](docs/ollama.md) measures real generation and planning calls separately.

**With Qwen generating answers**, the neural ranker matched a minimum repair on all 20 repairable regressions in 39 consistent cases, using **110 LLM calls**. Fixed order used 129 and exhaustive replay used 220 for the same recovery count. One case produced different baseline results and was excluded from that comparison. The [raw measurements](experiments/results/qwen2.5-coder-7b.csv) include all 40 cases and 749 calls. These results come from a single local run.

## Scope

- The reference pipeline uses word windows, BM25, sparse cosine similarity with optional synonym groups, reciprocal rank fusion, a configurable reranker and deterministic first-sentence extraction.
- Answer checks normalize whitespace and case. Citations must match by ID and appear in the selected context. The evaluator does not judge paraphrases or prove that a passage entails an answer.
- Use the [Python adapter](docs/integration.md#connect-an-existing-pipeline) for custom retrievers, deployed generators or private indexes. The built-in Ollama adapters use the local service on port 11434 and never download a model.
- JSON reports contain document text. Keep sensitive files in the ignored `local/` or `reports/` directories, and review reports before sharing.

[Integration guide](docs/integration.md) · [Training experiment](experiments/README.md) · [Ollama measurements](docs/ollama.md)
