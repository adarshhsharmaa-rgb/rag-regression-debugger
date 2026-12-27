import io
import json
import shutil
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from ragdebug import diagnose
from ragdebug.__main__ import main
from ragdebug.suite import compare, load_suite

MANIFEST = Path(__file__).resolve().parents[1] / "demo" / "handbook" / "suite.json"


class SuiteTests(unittest.TestCase):
    def test_whole_rollback_breaks_two_current_answers(self):
        report = compare(MANIFEST)
        self.assertFalse(report["passed"])
        self.assertEqual([c["status"] for c in report["checks"]],
                         ["regression", "updated", "updated", "healthy"])
        self.assertEqual((report["replays"], report["impact_checks"]), (1, 8))
        self.assertEqual(report["pipeline_runs"], 25)
        self.assertEqual(report["planner_calls"], 0)
        self.assertNotIn("inputs", report)
        whole, page = report["impact"]
        self.assertEqual(whole["broken"], ["hosted-timeout", "team-parallelism"])
        self.assertFalse(whole["all_checks_pass"])
        self.assertEqual(page["document"], "artifact-retention.md")
        self.assertEqual(page["fixed"], ["production-retention"])
        self.assertEqual(page["broken"], [])
        self.assertTrue(page["all_checks_pass"])

    def test_optional_inputs_reconstruct_every_check_without_repeating_the_corpus(self):
        report = compare(MANIFEST, include_inputs=True)
        inputs = report["inputs"]
        for check, original in zip(inputs["checks"], load_suite(MANIFEST), strict=True):
            self.assertNotIn("candidate", check)
            self.assertNotIn("baseline", check)
            case = {**check, "baseline": inputs["baseline"], "candidate": inputs["candidate"]}
            self.assertEqual(case, original)

    def test_repaired_folder_passes_without_replays(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "docs"
            shutil.copytree(MANIFEST.parent, folder)
            shutil.copyfile(folder / "v1/artifact-retention.md", folder / "v2/artifact-retention.md")
            result = compare(folder / "suite.json")
            self.assertTrue(result["passed"])
            self.assertEqual(result["replays"], 0)
            self.assertEqual(result["impact"], [])

    def test_loaded_releases_have_independent_settings(self):
        cases = load_suite(MANIFEST)
        cases[0]["candidate"]["retrieval"]["k"] = 45
        self.assertEqual(cases[0]["baseline"]["retrieval"]["k"], 5)
        self.assertEqual(cases[1]["candidate"]["retrieval"]["k"], 5)
        self.assertEqual(load_suite(MANIFEST)[0]["candidate"]["retrieval"]["k"], 5)

    def test_oversized_page_trial_preserves_the_whole_corpus_result(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "docs"
            shutil.copytree(MANIFEST.parent, folder)
            # The larger baseline page cannot fit next to the new release's other content.
            (folder / "v1/artifact-retention.md").write_text(
                "# Artifact retention\nAtlas Build keeps production artifacts for 30 days. " + "x" * 28_000,
                encoding="utf-8",
            )
            (folder / "v2/appendix.txt").write_text("y" * 28_000, encoding="utf-8")
            result = compare(folder / "suite.json")
            full, page = result["impact"]
            self.assertEqual(full["fixed"], ["production-retention"])
            self.assertIn("50,000", page["infeasible"])
            self.assertEqual(result["impact_checks"], 4)

    def test_cli_exit_code_and_extract(self):
        command = ["suite", str(MANIFEST)]
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(command + ["--check"]), 1)
        self.assertIn("Restore artifact-retention.md", stdout.getvalue())
        with redirect_stdout(io.StringIO()) as extracted:
            self.assertEqual(main(command + ["--extract", "production-retention"]), 0)
        loaded = json.loads(extracted.getvalue())
        self.assertEqual(diagnose(loaded)["repairs"], [["corpus"]])

    def test_subfolders_text_and_overrides(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            sub = folder / "release" / "guide"
            sub.mkdir(parents=True)
            (sub / "build-cache.txt").write_text("Cache is disabled.", encoding="utf-8")
            (sub / ".ignored.md").write_text("Not a document.", encoding="utf-8")
            (sub / "debug.log").write_text("Internal logs.", encoding="utf-8")
            gold = {"answer": "Cache is disabled.", "citation": "guide/build-cache.txt"}
            manifest = {
                "baseline": {"documents": "release"},
                "candidate": {"documents": "release", "retrieval": {"mode": "bm25", "k": 1}},
                "checks": [{"id": "cache", "question": "What is the build cache?",
                            "expected": {"baseline": gold, "candidate": gold}}],
            }
            path = folder / "release.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            case = load_suite(path)[0]
            self.assertEqual(case["candidate"]["retrieval"]["k"], 1)
            self.assertEqual(len(case["baseline"]["corpus"]), 1)
            self.assertEqual(case["baseline"]["corpus"][0]["title"], "build cache")
            self.assertTrue(compare(path)["passed"])

    def test_rejects_parent_directory_and_duplicate_checks(self):
        with TemporaryDirectory() as root:
            dest = Path(root) / "suite"
            shutil.copytree(MANIFEST.parent, dest)
            path = dest / "suite.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["checks"].append(data["checks"][0])
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_suite(path)
            data["candidate"]["documents"] = ".."
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inside"):
                load_suite(path)
