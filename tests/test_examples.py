import unittest
from collections import Counter

from ragdebug.examples import examples
from ragdebug.pipeline import STAGES, run


def answer(case, pipeline):
    trace = run(case["question"], pipeline)
    return {key: trace[key] for key in ("answer", "citation")}


class ExampleTests(unittest.TestCase):
    def test_coverage(self):
        suite = examples()
        self.assertEqual(len(suite), 40)
        self.assertEqual(len({case["id"] for case in suite}), len(suite))
        self.assertEqual(len({case["question"] for case in suite}), len(suite))
        self.assertEqual(Counter(c["truth"]["status"] for c in suite),
                         {"regression": 32, "healthy": 4, "updated": 4})
        singles = [c["truth"]["repairs"][0][0] for c in suite
                   if len(c["truth"]["repairs"]) == 1 and len(c["truth"]["repairs"][0]) == 1]
        self.assertEqual(Counter(singles), {stage: 4 for stage in STAGES})

    def test_release_expectations_without_the_planner(self):
        for case in examples():
            with self.subTest(case=case["id"]):
                status = case["truth"]["status"]
                expected = case["expected"]
                self.assertEqual(answer(case, case["baseline"]), expected["baseline"])
                actual = answer(case, case["candidate"])
                if status == "regression":
                    self.assertNotEqual(actual, expected["candidate"])
                else:
                    self.assertEqual(actual, expected["candidate"])
                    self.assertEqual(actual == expected["baseline"], status == "healthy")
                    self.assertEqual(case["truth"]["repairs"], [])

    def test_declared_repairs_work_and_need_each_stage(self):
        for case in examples():
            for repair in case["truth"]["repairs"]:
                with self.subTest(case=case["id"], repair=repair):
                    target = case["expected"]["candidate"]
                    recovered = dict(case["candidate"])
                    for key in repair:
                        recovered[key] = case["baseline"][key]
                    self.assertEqual(answer(case, recovered), target)
                    for key in repair:
                        omitted = {**recovered, key: case["candidate"][key]}
                        self.assertNotEqual(answer(case, omitted), target)

    def test_unrecoverable_answers_are_missing_from_both_snapshots(self):
        missing = [c for c in examples() if c["truth"] == {"status": "regression", "repairs": []}]
        self.assertEqual(len(missing), 2)
        for case in missing:
            for version in ("baseline", "candidate"):
                for doc in case[version]["corpus"]:
                    self.assertNotIn(case["expected"]["candidate"]["answer"], doc["text"])

    def test_editing_an_example_does_not_change_the_baseline_or_next_run(self):
        demo = examples()[0]
        demo["candidate"]["corpus"][0]["text"] = "Changed for this run."
        demo["candidate"]["retrieval"]["k"] = 1
        self.assertNotEqual(demo["candidate"]["corpus"], demo["baseline"]["corpus"])
        self.assertEqual(examples()[0]["candidate"]["corpus"], demo["baseline"]["corpus"])
        self.assertNotEqual(examples()[0]["candidate"]["retrieval"]["k"], 1)
