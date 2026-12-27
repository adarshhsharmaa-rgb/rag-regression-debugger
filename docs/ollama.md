# Measuring local model calls

The debugger can use a language model for two independent jobs. A **planner** chooses which rollback to try next. A **generator** answers the question from the passages selected by each replay. Python validates both responses and grades the answer and citation against the current release requirements.

These measurements use the 40 fictional release pairs and a local copy of `qwen2.5-coder:7b` (Ollama ID `dae161e27b0e`, Q4_K_M). The settings were Ollama 0.40.26, a 4,096-token model context, temperature 0 and seed 0. Model outputs can still vary with the runtime, weights and hardware. The debugger sends requests only to the loopback service on port 11434. Verify that your chosen model runs locally before using sensitive inputs.

## Planning with a fixed generator

The first experiment changes only the planner. All runs use the same deterministic answer extractor as the annotated test cases. Each budget is the maximum number of interventions per case, in addition to the two release runs.

| Budget | Minimum repairs found by Qwen | Intervention replays | Qwen planning calls | False alarms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13/30 | 32 | 32 | 0/8 |
| 3 | 26/30 | 63 | 48 | 0/8 |
| 5 | 30/30 | 68 | 53 | 0/8 |

At budget five, the [small neural ranker](../experiments/README.md) also found all 30 repairs and used 49 replays. It made 41 local forward passes and zero LLM calls. A planner is skipped when only one rollback of the current size remains.

Run this from the repository root with an installed Ollama model.

```python
from ragdebug.benchmark import benchmark
from ragdebug.ollama import OllamaPlanner

for budget in (1, 3, 5):
    result = benchmark(budget, planner=OllamaPlanner("qwen2.5-coder:7b"))[-1]
    print(budget, result["localized"], result["replays"], result["planner_calls"])
```

## Generating answers on every replay

Try one case first. The full run makes hundreds of local inference requests.

```sh
python -m experiments.ollama_replay --model qwen2.5-coder:7b --case pro-restore --include-planner
python -m experiments.ollama_replay --model qwen2.5-coder:7b --budget 5 --include-planner
```

The [experiment](../experiments/ollama_replay.py) prints JSON to standard output and progress to standard error. Add `--csv` to reproduce the [per-case data format](../experiments/results/qwen2.5-coder-7b.csv). Omit `--include-planner` to run only the first four policies. The generator sees the question and selected passages. The expected answer and benchmark labels stay outside the model request.

Each policy runs the original releases and all its trials independently. For each case, the experiment compares the exact answer, source ID and grade from each shared run with the exhaustive result. A disagreement excludes the case from the paired repair count. The cost totals still include every call. An empty context causes an automatic abstention, so a pipeline run can require zero generation calls.

For **Pro restore**, every search identified reranking. Exhaustive search made nine generation calls. Fixed order made five. The guided rules and the neural ranker each made three. Using Qwen in both roles made five generation calls and two planning calls.

### Results with a budget of five

In one run, 39 of 40 cases gave consistent results across the shared trials. The baseline for `email-quota` passed in the exhaustive search and failed during the other searches. The paired comparison excludes that case. The remaining cases included 22 regressions, four invalid baselines, nine healthy answers and four valid updates. Exhaustive replay found a repair for 20 of the 22 regressions.

| Policy | Minimum repairs matched | Replays | Qwen generation calls | Qwen planning calls | LLM calls across 39 cases | LLM calls across all 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exhaustive | 20/20 | 142 | 220 | 0 | 220 | 229 |
| Fixed order | 20/20 | 51 | 129 | 0 | 129 | 131 |
| Guided | 19/20 | 33 | 111 | 0 | 111 | 113 |
| Neural ranker | 20/20 | 32 | 110 | 0 | 110 | 112 |
| Qwen planner | 20/20 | 47 | 125 | 37 | 162 | 164 |

Only the final column includes the inconsistent case. All five strategies together made 749 LLM calls. The neural ranker used 26 additional small forward passes. It found a minimum repair on every comparable, repairable regression with **19 fewer Qwen calls than fixed order** and **110 fewer than exhaustive search**. The guided policy reached its budget on `image-size`.

The number of repairable regressions differs from the deterministic benchmark because changing the generator changes which answers pass. The live comparison uses the minimum rollbacks observed with Qwen. To check the totals in the CSV, filter to `consistent_case = True`, group by `strategy`, count true values in `matches_minimum` and sum `llm_calls`.

The bounded policies stop at the first successful minimum. Exhaustive search checks every combination to discover ties and larger alternatives. Compare against fixed order to measure the benefit of prioritization separately from stopping early. The counts measure requests, without assuming equal prompt lengths, runtime or cost.
