"""Check the paired experiment without an installed LLM."""

import csv
import io
import json
import unittest
from unittest.mock import patch

from experiments.ollama_replay import compare_case, summarize, write_csv
from ragdebug.examples import examples


def answer(request):
    prompt = json.loads(request["messages"][1]["content"])
    if "choices" in prompt:
        return '{"choice":0}'
    return json.dumps({"answer": prompt["passages"][0]["text"], "source": 1})


class LiveExperimentTests(unittest.TestCase):
    @patch("ragdebug.ollama._chat", side_effect=answer)
    def test_calls_include_both_reference_runs_and_only_llm_planning(self, chat):
        case = examples()[0]
        case["truth"]["repairs"] = []  # Only the live exhaustive result is relevant.
        row = compare_case(case, "local", 5, include_planner=True)
        summary = summarize([row])
        self.assertTrue(row["consistent"])
        self.assertEqual(summary["repairable_on_consistent_cases"], 1)
        totals = summary["policies"]
        self.assertEqual(sum(policy["llm_calls"] for policy in totals.values()), chat.call_count)
        self.assertGreater(totals["learned"]["planner_calls"], 0)
        self.assertEqual(totals["learned"]["llm_calls"], 3)
        self.assertGreater(totals["ollama"]["llm_calls"], totals["ollama"]["generator_calls"])
        self.assertGreater(totals["exhaustive"]["llm_calls"], totals["learned"]["llm_calls"])
        for data in totals.values():
            self.assertEqual(data["matched_on_consistent_cases"], 1)
            self.assertEqual(data["llm_calls_on_consistent_cases"], data["llm_calls"])
        output = io.StringIO()
        write_csv([row], output)
        records = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(records), 5)
        self.assertEqual(sum(int(r["llm_calls"]) for r in records), chat.call_count)
        self.assertTrue(all(r["repairs"] == "reranking" for r in records))

    @patch("ragdebug.ollama._chat", side_effect=answer)
    def test_stochastic_disagreement_excludes_comparison_but_preserves_cost(self, chat):
        case = examples()[0]
        count = 0

        def unstable(payload):
            nonlocal count
            count += 1
            return '{"answer":"","source":0}' if count == 1 else answer(payload)

        chat.side_effect = unstable
        row = compare_case(case, "local", 5)
        summary = summarize([row])
        self.assertFalse(row["consistent"])
        self.assertEqual(summary["inconsistent_ids"], ["pro-restore"])
        self.assertEqual(summary["consistent_cases"], 0)
        self.assertEqual(summary["policies"]["learned"]["llm_calls_on_consistent_cases"], 0)
        self.assertEqual(summary["policies"]["exhaustive"]["statuses"], {"invalid_baseline": 1})
        self.assertEqual(sum(r["llm_calls"] for r in summary["policies"].values()), chat.call_count)

    @patch("ragdebug.ollama._chat", side_effect=answer)
    def test_empty_context_is_a_pipeline_run_but_no_generation_call(self, chat):
        case = examples()[0]
        case["candidate"]["corpus"] = []
        row = compare_case(case, "local", 0)
        self.assertEqual(row["results"]["guided"]["generator_calls"], 1)
        self.assertEqual(row["results"]["guided"]["pipeline_runs"], 2)
        self.assertEqual(row["results"]["guided"]["outcome"], "budget_exhausted")
        self.assertEqual(row["results"]["exhaustive"]["outcome"], "recovered")
