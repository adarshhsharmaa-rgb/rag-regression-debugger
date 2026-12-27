import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ragdebug.__main__ import main
from ragdebug.examples import examples


class CommandTests(unittest.TestCase):
    def command(self, *args, stdin="", code=0):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
            actual = main(list(args))
        self.assertEqual(actual, code, err.getvalue())
        if code == 2:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue().startswith("ragdebug: "))
            self.assertNotIn("Traceback", err.getvalue())
            return err.getvalue()
        self.assertEqual(err.getvalue(), "")
        return out.getvalue()

    def test_list_and_export_include_the_complete_case_without_labels(self):
        listing = self.command("list").splitlines()
        self.assertEqual([line.split(maxsplit=1) for line in listing],
                         [[c["id"], c["title"]] for c in examples()])
        for slug in ("pro-restore", "queue-size", "login-link"):
            with self.subTest(slug=slug):
                source = next(c for c in examples() if c["id"] == slug)
                del source["truth"]
                self.assertEqual(json.loads(self.command("export", slug)), source)
        self.assertIn("Unknown example", self.command("export", "missing-example", code=2))

    def test_export_round_trips_through_stdin_and_utf8_file(self):
        exported = self.command("export")
        built_in = json.loads(self.command("diagnose", "--json"))
        self.assertEqual(built_in["id"], "pro-restore")
        piped = self.command("diagnose", "-", "--json", stdin=exported)
        self.assertEqual(json.loads(piped), built_in)
        bom = self.command("diagnose", "-", "--json", stdin="\ufeff" + exported)
        self.assertEqual(json.loads(bom), built_in)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "release pair.json"
            path.write_text(exported, encoding="utf-8-sig")
            self.assertEqual(json.loads(self.command("diagnose", str(path), "--json")), built_in)

    def test_check_fails_for_a_regression_even_after_a_successful_replay(self):
        text = self.command("diagnose", "pro-restore", "--check", code=1)
        for fragment in ("[regression]", "7 days", "30 days", "recovered", "reranking"):
            self.assertIn(fragment, text)
        unverified = self.command("diagnose", "--budget", "0", "--check", "--json", code=1)
        self.assertEqual(json.loads(unverified)["outcome"], "budget_exhausted")

    def test_check_reports_invalid_baseline_and_accepts_valid_release_changes(self):
        case = json.loads(self.command("export"))
        case["expected"]["baseline"]["answer"] = "Outdated baseline"
        output = self.command("diagnose", "-", "--check", "--json", stdin=json.dumps(case), code=1)
        self.assertEqual(json.loads(output)["status"], "invalid_baseline")
        for slug, status in (("login-link", "updated"), ("data-format", "healthy")):
            report = json.loads(self.command("diagnose", slug, "--check", "--json"))
            self.assertEqual(report["status"], status)
            self.assertEqual(report["replays"], 0)

    def test_bad_json_invalid_settings_and_missing_paths_are_input_errors(self):
        case = json.loads(self.command("export"))
        case["candidate"]["retrieval"]["k"] = False
        for raw in ("{", "null", "{}", json.dumps(case)):
            with self.subTest(prefix=raw[:24]):
                self.command("diagnose", "-", "--check", stdin=raw, code=2)
        with TemporaryDirectory() as folder:
            missing = Path(folder) / "unknown.json"
            self.assertIn(missing.name, self.command("diagnose", str(missing), code=2))
        self.assertIn("budget", self.command("diagnose", "--budget", "-1", code=2))

    def test_explicit_exhaustive_search_prints_alternative_repairs(self):
        output = self.command("diagnose", "queue-size", "--strategy", "exhaustive", "--json")
        self.assertEqual(json.loads(output)["repairs"], [["retrieval"], ["generation"]])

    def test_benchmark_accepts_zero_budget_and_outputs_json_or_a_table(self):
        rows = json.loads(self.command("benchmark", "--budget", "0", "--json"))
        self.assertEqual([r["replays"] for r in rows[:3]], [0, 0, 0])
        self.assertGreater(rows[-1]["replays"], 0)
        table = self.command("benchmark")
        for keyword in ("Localized", "guided", "ordered", "exhaustive"):
            self.assertIn(keyword, table)

    def test_ollama_failure_is_reported_without_falling_back_to_guided(self):
        with patch("ragdebug.__main__.OllamaPlanner") as planner:
            planner.return_value.side_effect = RuntimeError("Model offline")
            error = self.command("diagnose", "--ollama", "local-test", "--json", code=2)
            self.assertIn("Model offline", error)
            planner.assert_called_once_with("local-test")

    def test_repair_outputs_standalone_current_case_for_ci(self):
        for slug, choice in (("queue-size", "2"), ("pro-restore", "1"), ("sync-period", "1")):
            fixed = self.command("repair", slug, "--choice", choice)
            checked = self.command("diagnose", "-", "--check", "--json", stdin=fixed)
            self.assertEqual(json.loads(checked)["status"], "healthy")
            self.assertNotIn("truth", json.loads(fixed))
        self.command("repair", "pro-restore", "--choice", "2", code=2)
        self.command("repair", "archive-price", code=2)

    def test_cli_distinguishes_generation_and_planner_calls(self):
        with patch("ragdebug.ollama._chat") as chat:
            chat.side_effect = [
                '{"answer":"Pro projects can be restored for 30 days after deletion.","source":1}',
                '{"answer":"","source":0}',
                '{"answer":"Pro projects can be restored for 30 days after deletion.","source":1}',
            ]
            data = json.loads(self.command("diagnose", "--generator", "sample", "--json", "--check", code=1))
        self.assertEqual(data["generator_model"], "sample")
        self.assertEqual(data["generator_calls"], 3)
        self.assertEqual(data["planner_calls"], 0)
        self.assertEqual(data["outcome"], "recovered")
