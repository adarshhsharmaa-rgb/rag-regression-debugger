import unittest
from copy import deepcopy

from ragdebug.investigate import MAX_REPLAYS, diagnose, validate_case
from ragdebug.pipeline import STAGES, run


def incident():
    """Both sources match. The candidate reverses their order before selection."""
    baseline = {
        "corpus": [
            {"id": "live", "title": "Orbit quota", "text": "10 units."},
            {"id": "old", "title": "Orbit quota", "text": "20 units."},
        ],
        "chunking": {"size": 32, "overlap": 0},
        "embedding": {"mode": "literal"},
        "retrieval": {"mode": "bm25", "k": 2},
        "reranking": {"mode": "passthrough", "keep": 1},
        "generation": {"mode": "first"},
    }
    candidate = deepcopy(baseline)
    candidate["reranking"]["mode"] = "reverse"
    return {
        "question": "Orbit quota?",
        "baseline": baseline,
        "candidate": candidate,
        "expected": {
            "baseline": {"answer": "10 units.", "citation": "live"},
            "candidate": {"answer": "10 units.", "citation": "live"},
        },
    }


class InvestigationTests(unittest.TestCase):
    def test_citation_is_required_even_when_the_answer_matches(self):
        case = incident()
        case["candidate"]["corpus"][1]["text"] = "10 units."
        report = diagnose(case)
        self.assertTrue(report["candidate"]["answer_ok"])
        self.assertFalse(report["candidate"]["citation_ok"])
        self.assertEqual(report["status"], "regression")
        self.assertEqual(report["repairs"], [["reranking"]])
        self.assertEqual(report["restored"]["citation"], "live")

    def test_control_cases_skip_all_rollbacks(self):
        healthy = incident()
        healthy["candidate"] = deepcopy(healthy["baseline"])
        healthy["expected"]["candidate"]["answer"] = "  10   UNITS.\n"
        updated = incident()
        updated["expected"]["candidate"] = {"answer": "20 units.", "citation": "old"}
        invalid = incident()
        invalid["expected"]["baseline"]["answer"] = "Incorrect."
        for status, case in (("healthy", healthy), ("updated", updated), ("invalid_baseline", invalid)):
            with self.subTest(status=status):
                report = diagnose(case, strategy="exhaustive")
                self.assertEqual(report["status"], status)
                self.assertEqual(report["outcome"], "skipped")
                self.assertEqual(report["pipeline_runs"], 2)
                self.assertEqual(report["history"], [])
                self.assertEqual(report["repairs"], [])
                self.assertIsNone(report["restored"])

    def test_partial_grades_are_reported_without_exposing_them_to_the_planner(self):
        case = incident()
        case["candidate"]["corpus"][1]["text"] = "10 units."
        case["candidate"]["embedding"]["mode"] = "concept"

        def planner(**data):
            if data["history"]:
                self.assertEqual(set(data["history"][0]), {"answer", "citation", "stages", "passed"})
                return ("reranking",)
            return ("embedding",)

        first, second = diagnose(case, planner=planner)["history"]
        self.assertTrue(first["answer_ok"])
        self.assertFalse(first["citation_ok"])
        self.assertFalse(first["passed"])
        self.assertTrue(second["citation_ok"] and second["answer_ok"] and second["passed"])

    def test_explicit_abstention_is_a_valid_expected_update(self):
        case = incident()
        case["candidate"]["corpus"] = []
        case["expected"]["candidate"] = {"answer": "", "citation": None}
        self.assertEqual(diagnose(case)["status"], "updated")
        for answer, source in [("10 units.", None), ("", "old"), ("  ", None)]:
            case["expected"]["candidate"] = {"answer": answer, "citation": source}
            with self.assertRaises(ValueError):
                validate_case(case)

    def test_restoring_the_old_answer_can_still_fail_the_current_requirement(self):
        case = incident()
        case["expected"]["candidate"]["answer"] = "30 units."
        report = diagnose(case)
        self.assertEqual(report["history"][0]["answer"], "10 units.")
        self.assertFalse(report["history"][0]["passed"])
        self.assertEqual(report["outcome"], "unresolved")
        self.assertTrue(report["search_complete"])
        self.assertIsNone(report["restored"])

    def test_budget_counts_only_trials_and_no_rollback_exists_for_identical_snapshots(self):
        case = incident()
        report = diagnose(case, budget=0)
        self.assertEqual(report["outcome"], "budget_exhausted")
        self.assertEqual(report["pipeline_runs"], 2)
        self.assertFalse(report["minimum_sets_complete"])
        case["candidate"] = deepcopy(case["baseline"])
        case["expected"]["candidate"]["answer"] = "Changed requirement."
        report = diagnose(case)
        self.assertEqual(report["outcome"], "unresolved")
        self.assertEqual(report["possible"], 0)
        self.assertEqual(report["replays"], 0)

    def test_two_faults_require_a_joint_rollback(self):
        case = incident()
        case["candidate"]["corpus"][0]["text"] = "99 units."
        limited = diagnose(case, budget=2)
        self.assertEqual(limited["outcome"], "budget_exhausted")
        self.assertFalse(any(row["passed"] for row in limited["history"]))
        self.assertFalse(limited["search_complete"])
        report = diagnose(case, budget=3)
        self.assertEqual(report["repairs"], [["corpus", "reranking"]])
        self.assertEqual(report["outcome"], "recovered")
        self.assertEqual(report["pipeline_runs"], 5)
        self.assertTrue(report["search_complete"])

    def test_exhaustive_reports_tied_minima_but_excludes_successful_supersets(self):
        case = incident()
        case["baseline"]["retrieval"]["k"] = 1
        one = diagnose(case, strategy="ordered")
        self.assertEqual(one["repairs"], [["retrieval"]])
        self.assertFalse(one["minimum_sets_complete"])
        both = diagnose(case, strategy="exhaustive", budget=2)
        self.assertEqual(both["repairs"], [["retrieval"], ["reranking"]])
        self.assertTrue(both["minimum_sets_complete"])
        self.assertFalse(both["search_complete"])
        full = diagnose(case, strategy="exhaustive")
        self.assertEqual(full["repairs"], both["repairs"])
        self.assertTrue(full["search_complete"])
        self.assertEqual(full["replays"], 3)
        self.assertTrue(all(row["passed"] for row in full["history"]))

    def test_guided_search_prioritizes_observable_change_in_context_order(self):
        case = incident()
        case["candidate"]["chunking"]["size"] = 16  # Same actual chunks.
        self.assertEqual(diagnose(case, budget=1)["repairs"], [["reranking"]])
        ordered = diagnose(case, budget=1, strategy="ordered")
        self.assertEqual(ordered["outcome"], "budget_exhausted")

    def test_six_stage_search_handles_non_monotonic_repairs(self):
        case = incident()
        case["baseline"] = dict.fromkeys(STAGES, "old")
        case["candidate"] = dict.fromkeys(STAGES, "new")
        # A pair fixes the failure, but adding a third rollback breaks it again.
        wanted = [["corpus", "generation"], ["embedding", "retrieval"]]

        def replay(question, snapshot):
            reverted = [key for key in STAGES if snapshot[key] == "old"]
            ok = reverted in wanted or len(reverted) == len(STAGES)
            passage = {"id": "p", "doc_id": "live", "text": "10 units.", "title": "Orbit"}
            return {
                "chunks": [passage], "retrieved": [passage], "ranked": [passage],
                "answer": "10 units." if ok else "20 units.", "citation": "live",
            }

        settings = dict(runner=replay, validate_snapshot=lambda _: None, strategy="exhaustive")
        full = diagnose(case, **settings)
        self.assertEqual(full["repairs"], wanted)
        self.assertEqual(full["replays"], 63)
        self.assertEqual(full["pipeline_runs"], 65)
        self.assertEqual(len({tuple(row["stages"]) for row in full["history"]}), 63)
        self.assertEqual(sum(row["passed"] for row in full["history"]), 3)
        partial = diagnose(case, budget=21, **settings)  # 6 singletons + 15 pairs
        self.assertEqual(partial["repairs"], wanted)
        self.assertTrue(partial["minimum_sets_complete"])
        self.assertFalse(partial["search_complete"])

    def test_planner_sees_only_observations_and_cannot_mutate_later_trials(self):
        case = incident()
        case["title"] = "hidden diagnosis"
        case["expected"]["candidate"]["answer"] = "hidden target"
        case["candidate"]["embedding"]["mode"] = "concept"
        case["candidate"]["generation"]["mode"] = "last"
        original = deepcopy(case)
        calls = []

        def planner(**data):
            self.assertEqual(set(data), {"question", "choices", "baseline", "candidate", "history"})
            self.assertNotIn("hidden", repr(data))
            for release in ("baseline", "candidate"):
                self.assertNotIn("passed", data[release])
                data[release]["chunks"].clear()
            calls.append(len(data["history"]))
            data["history"].clear()
            return data["choices"].pop()

        def runner(question, pipeline):
            trace = run(question, pipeline)
            pipeline["corpus"].clear()
            return trace

        report = diagnose(case, planner=planner, runner=runner, budget=3)
        self.assertEqual(case, original)
        self.assertEqual(calls, [0, 1])  # The third singleton is the only choice left.
        self.assertEqual(report["planner_calls"], len(calls))
        self.assertEqual(len(report["history"]), 3)
        self.assertEqual(len(report["candidate"]["chunks"]), 2)
        self.assertTrue(all(row["citation"] for row in report["history"]))

    def test_rejects_invalid_search_parameters_and_out_of_menu_choices(self):
        case = incident()
        case["candidate"]["embedding"]["mode"] = "concept"
        for budget in (-1, 1.0, True, MAX_REPLAYS + 1):
            with self.assertRaises(ValueError):
                diagnose(case, budget=budget)
        with self.assertRaises(ValueError):
            diagnose(case, strategy="invalid")
        with self.assertRaises(ValueError):
            diagnose(case, planner=lambda **data: ("embedding", "reranking"))
        with self.assertRaises(ValueError):
            diagnose(case, planner=lambda **data: ("reranking",), strategy="ordered")

    def test_cross_release_chunk_expansion_is_checked_before_any_execution(self):
        case = incident()
        case["baseline"]["chunking"] = {"size": 200, "overlap": 199}
        case["candidate"]["corpus"][0]["text"] = "word " * 1000
        # Each release fits on its own. Swapping the chunker would exceed the cap.
        with self.assertRaisesRegex(ValueError, "expanded"):
            diagnose(case, runner=lambda *_: self.fail("Unexpected execution"))

    def test_reused_trace_buffer_cannot_overwrite_baseline_or_trial(self):
        case = incident()
        buffer = {}

        def runner(question, config):
            buffer.clear()
            buffer.update(run(question, config))
            return buffer

        result = diagnose(case, runner=runner)
        buffer.clear()
        self.assertEqual(result["status"], "regression")
        self.assertEqual(result["baseline"]["answer"], "10 units.")
        self.assertEqual(result["candidate"]["answer"], "20 units.")
        self.assertEqual(result["restored"]["answer"], "10 units.")

    def test_custom_validator_cannot_change_releases_or_replays(self):
        case = incident()
        original = deepcopy(case)

        def validate(settings):
            settings["corpus"].clear()

        result = diagnose(case, validate_snapshot=validate)
        self.assertEqual(result["repairs"], [["reranking"]])
        self.assertEqual(case, original)

    def test_evidence_considers_source_even_if_passage_ids_are_reused(self):
        def runner(question, pipeline):
            result = run(question, pipeline)
            for key in ("chunks", "retrieved", "ranked"):
                for passage in result[key]:
                    passage.update(id="top", text="Same snippet.")
            return result

        report = diagnose(incident(), runner=runner)
        self.assertNotIn("The generator received the same passages in the same order.", report["observations"])
        self.assertEqual(report["repairs"], [["reranking"]])
