import unittest
from copy import deepcopy

from ragdebug import STAGES, diagnose, repair, run
from ragdebug.examples import examples


class AdapterTests(unittest.TestCase):
    def test_supports_project_specific_stage_ids(self):
        sample = examples()[0]
        case = deepcopy(sample)
        for side in ("baseline", "candidate"):
            case[side] = {stage: side if stage in ("chunking", "reranking") else "baseline"
                          for stage in STAGES}
        seen = []

        def validate(snapshot):
            self.assertTrue(all(label in ("baseline", "candidate") for label in snapshot.values()))

        def execute(question, snapshot):
            seen.append(snapshot)
            return run(question, {stage: sample[side][stage] for stage, side in snapshot.items()})

        report = diagnose(case, runner=execute, validate_snapshot=validate)
        self.assertEqual(report["repairs"], [["reranking"]])
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[-1]["reranking"], "baseline")
        self.assertEqual(seen[-1]["chunking"], "candidate")

    def test_claimed_citation_must_appear_in_supplied_context(self):
        case = examples()[0]

        def runner(question, pipeline):
            trace = run(question, pipeline)
            if pipeline["reranking"]["mode"] == "reverse":
                trace.update(case["expected"]["candidate"])
            return trace

        result = diagnose(case, runner=runner)
        self.assertTrue(result["candidate"]["answer_ok"])
        self.assertFalse(result["candidate"]["citation_ok"])
        self.assertEqual(result["status"], "regression")

    def test_incomplete_trace_is_an_integration_error(self):
        for trace in ({}, {"answer": "yes", "citation": "d", "chunks": [{}]}):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                diagnose(examples()[0], runner=lambda question, snapshot: trace)

    def test_repair_preserves_unrelated_candidate_changes(self):
        original = examples()[0]
        fixed = repair(original)
        self.assertNotIn("truth", fixed)
        for stage in STAGES:
            side = "baseline" if stage == "reranking" else "candidate"
            self.assertEqual(fixed["candidate"][stage], original[side][stage])
        fixed["candidate"]["corpus"].clear()
        self.assertEqual(len(original["candidate"]["corpus"]), 2)
        self.assertEqual(len(fixed["baseline"]["corpus"]), 2)
