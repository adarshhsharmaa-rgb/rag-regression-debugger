import unittest
from unittest.mock import patch

from ragdebug.benchmark import benchmark, evaluate
from ragdebug.examples import examples
from ragdebug.investigate import MAX_REPLAYS, diagnose


class BenchmarkTests(unittest.TestCase):
    def test_reproducible_totals_and_per_case_budget(self):
        results = benchmark(budget=3)
        self.assertEqual([r["strategy"] for r in results], ["guided", "ordered", "learned", "exhaustive"])
        for report, hits, trials in zip(results, (26, 26, 26, 30), (44, 74, 44, 212)):
            with self.subTest(strategy=report["strategy"]):
                self.assertEqual(report["cases"], 40)
                self.assertEqual(report["controls"], 8)
                self.assertEqual(report["false_alarms"], 0)
                self.assertEqual(report["statuses_correct"], 40)
                self.assertEqual(report["recoverable"], 30)
                self.assertEqual(report["recovered"], hits)
                self.assertEqual(report["localized"], hits)
                self.assertEqual(report["replays"], trials)
                self.assertEqual(report["recoveries_per_replay"], round(hits / trials, 4))
                self.assertEqual(report["pipeline_runs"], 80 + trials)
                self.assertEqual(report["planner_calls"], 36 if report["strategy"] == "learned" else 0)
                if report["strategy"] != "exhaustive":
                    self.assertTrue(all(row["replays"] <= 3 for row in report["rows"]))

    def test_exhaustive_search_recovers_all_ties_and_does_not_use_the_bounded_budget(self):
        guided, ordered, learned, exhaustive = benchmark(budget=0)
        for report in (guided, ordered, learned):
            self.assertEqual(report["replays"], 0)
            self.assertEqual(report["localized"], 0)
            self.assertIsNone(report["recoveries_per_replay"])
        self.assertEqual(exhaustive["outcomes"], {"recovered": 30, "unresolved": 2, "skipped": 8})
        for row in exhaustive["rows"]:
            self.assertCountEqual(row["repairs"], row["expected_repairs"], row["id"])

    def test_recovery_and_localization_are_scored_separately(self):
        case = examples()[0]
        case["truth"]["repairs"] = [["generation"]]
        report = evaluate([case], "guided", 1)
        self.assertEqual(report["recovered"], 1)
        self.assertEqual(report["localized"], 0)
        self.assertEqual(report["rows"][0]["repairs"], [["reranking"]])
        case["truth"] = {"status": "updated", "repairs": []}
        report = evaluate([case], "guided", 1)
        self.assertEqual(report["statuses_correct"], 0)
        self.assertEqual(report["false_alarms"], 1)

    def test_evaluation_labels_and_expected_answers_stay_out_of_planner_inputs(self):
        case = examples()[0]
        case["truth"]["note"] = "PRIVATE_FAULT_LABEL"
        case["expected"]["candidate"]["answer"] = "PRIVATE_RELEASE_REQUIREMENT"
        observations = []

        def choose(**inputs):
            self.assertNotIn("PRIVATE_", repr(inputs))
            self.assertEqual(set(inputs), {"baseline", "candidate", "question", "choices", "history"})
            observations.append(len(inputs["history"]))
            return inputs["choices"][0]

        with patch("ragdebug.benchmark.diagnose", wraps=diagnose) as replay:
            report = evaluate([case], "guided", 2, planner=choose)
        self.assertNotIn("truth", replay.call_args.args[0])
        self.assertEqual(observations, [0, 1])
        self.assertEqual(report["planner_calls"], 2)
        self.assertEqual(report["recovered"], 0)

    def test_optional_planner_is_separate_from_the_reference_strategies(self):
        rows = benchmark(budget=1, planner=lambda **inputs: inputs["choices"][0])
        self.assertEqual([r["strategy"] for r in rows], ["guided", "ordered", "learned", "exhaustive", "custom"])
        self.assertEqual([r["planner_calls"] for r in rows], [0, 0, 32, 0, 32])
        self.assertEqual(rows[-1]["localized"], rows[1]["localized"])
        self.assertEqual(rows[-1]["replays"], 32)

    def test_rejects_invalid_replay_limits(self):
        for budget in (-1, True, 0.5, None, MAX_REPLAYS + 1):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "budget"):
                benchmark(budget=budget)

    def test_only_model_backed_reports_include_a_model_name(self):
        def choose(**inputs):
            return inputs["choices"][0]

        choose.model = "sample-model:1b"
        rows = benchmark(budget=1, planner=choose)
        self.assertTrue(all("planner_model" not in row for row in rows[:-1]))
        self.assertEqual(rows[-1]["planner_model"], choose.model)

    def test_portable_neural_policy_at_budget_five(self):
        report = evaluate(examples(), "learned", 5)
        self.assertEqual((report["localized"], report["replays"], report["planner_calls"]), (30, 49, 41))
        self.assertFalse(any(row["replays"] for row in report["rows"] if row["status"] != "regression"))
