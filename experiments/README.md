# Can a tiny neural network choose a better replay?

Run this optional experiment from the repository root with Python 3.11+ and a
CPU build of PyTorch. It trains from scratch in memory. It needs no model
downloads, external data, GPU or Ollama server.

```sh
python -m experiments.learned_policy
```

The dashboard and CLI already include [trained weights](../ragdebug/data/policy.json).
Run `python -m ragdebug diagnose sandbox-lifetime --strategy learned --budget 5`
without PyTorch to use them. Inference uses the same two matrix products and
tanh activation in [plain Python](../ragdebug/learned.py).

To regenerate the weights, run
`python -m experiments.learned_policy --export ragdebug/data/policy.json`
from a checkout with PyTorch installed. The training script compares the
portable implementation to PyTorch on 256 random feature vectors before export.

## Results on 40 evaluation cases

Each cell gives **verified recoveries out of 30** and the total number of
intervention replays across all 40 cases. The budget applies per case.

| Budget | Fixed order | Guided rules | Learned ranking |
| ---: | ---: | ---: | ---: |
| 1 | 8/30 in 32 | 26/30 in 32 | 26/30 in 32 |
| 3 | 26/30 in 74 | 26/30 in 44 | 26/30 in 44 |
| 5 | 30/30 in 80 | 29/30 in 49 | 30/30 in 49 |

The learned policy tied the guided rules at budgets one and three. With five
replays it recovered the sandbox lifetime case on attempt four, where the rules
ran out of budget. It also needed one extra replay for the Starter projects case.
The two policies therefore used the same total number of replays.

Every recovered set matched an annotated minimum repair. The suite includes
eight controls that skip replay and two regressions with no available repair.
The counts exclude 80 baseline and candidate runs per policy and budget, model
inference, and all training costs. The learned policy made 32, 36 and 41 model
calls respectively. The debugger skips the model when only one choice remains.

## How the policy learns

1. Generate 512 questions about fictional observatories. Randomize competing
   manuals, synonyms, baseline settings and exactly three edits. Keep the
   station's required answer and citation fixed across releases.
2. Use the debugger's exhaustive search on each eligible regression. The 226
   passing-baseline, failing-candidate pairs yielded 1,582 interventions. A stage
   gets a positive target if it occurs in any smallest verified repair. Unchanged
   stages are masked out of the training loss.
3. Compare the two traces using 19 Boolean features. These describe answer
   equality and changes in passage content, order, counts, first passage and
   presence of the old answer during chunking, retrieval and reranking. The
   network receives no text, IDs, case annotations or expected answers.
4. Train a 19 → 24 → 6 network with a tanh hidden layer, masked binary
   cross-entropy and 150 full-batch Adam steps. Sum stage scores to rank the
   eligible rollbacks at each size. Python runs each selected experiment and
   independently checks both the answer and citation.
5. Load the fixed evaluation cases only after training. The script checks for
   disjoint questions, positive training targets for all six stages and agreement
   between verified recoveries and minimum repair annotations.

These runs used PyTorch 2.12.0+cpu, one CPU thread and seed 483. Two runs on
the same machine produced identical weights. The data are synthetic and share
the debugger's deterministic retrieval and extractive answer code. The model
ignores replay history and cannot directly learn interactions between stages.
One extra recovery in this small suite provides little evidence about new
corpora, different pipelines or production latency.
