import json
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from ragdebug.suite import compare
from ragdebug.web import Handler


class QuietHandler(Handler):
    def log_message(self, *args):
        pass


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, path, body=None, status=200, **headers):
        with self.subTest(path=path, status=status):
            conn = HTTPConnection(*self.server.server_address, timeout=5)
            try:
                if body is not None:
                    headers.setdefault("Content-Type", "application/json")
                conn.request("GET" if body is None else "POST", path, body=body, headers=headers)
                response = conn.getresponse()
                data = response.read()
                self.assertEqual(response.status, status, data[:100])
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy"))
                return json.loads(data) if "json" in response.getheader("Content-Type") else data
            finally:
                conn.close()

    def test_serves_only_the_dashboard_assets(self):
        self.assertIn(b"RAG Debugger", self.request("/"))
        for url in ("/style.css", "/mark.svg", "/app.js"):
            self.assertGreater(len(self.request(url)), 100)
        for url in ("/__main__.py", "/../README.md", "/api/diagnose"):
            self.request(url, status=404)

    def test_custom_diagnosis_and_comparison(self):
        cases = self.request("/api/cases")
        self.assertEqual(len(cases), 40)
        self.assertTrue(all("truth" not in case for case in cases))
        record = cases[0]
        result = self.request("/api/diagnose", json.dumps({"case": record, "budget": 1}))
        self.assertEqual(result["repairs"], [["reranking"]])
        record["candidate"]["reranking"] = record["baseline"]["reranking"]
        result = self.request("/api/diagnose", json.dumps({"case": record}))
        self.assertEqual(result["status"], "healthy")
        comparison = self.request("/api/benchmark?budget=1")
        self.assertEqual([r["localized"] for r in comparison], [26, 8, 26, 30])

    def test_rejects_unsupported_requests(self):
        self.request("/api/cases", status=403, Host="outside.invalid")
        # The server rejects these headers before consuming a body. Do not race
        # its connection close by transmitting a body after rejection.
        self.request("/api/diagnose", "", status=403, Origin="https://outside.invalid")
        self.request("/api/diagnose", "", status=415, **{"Content-Type": "text/plain"})
        self.request("/api/diagnose", "", status=413, **{"Content-Length": "2000001"})
        self.request("/api/benchmark?budget=-3", status=400)
        for payload in ("{", "[]", "{}", '{"case": 1}'):
            self.request("/api/diagnose", payload, status=400)

    def test_default_server_cannot_be_turned_into_a_model_client(self):
        self.assertEqual(self.request("/api/options"), {"ollama": None, "release": False})
        case = self.request("/api/cases")[0]
        with patch("ragdebug.ollama._chat") as request:
            for settings in ({"strategy": "ollama"}, {"generate": True},
                             {"generate": "yes"}, {"ollama": "model-from-browser"}):
                self.request("/api/diagnose", json.dumps({"case": case, **settings}), status=400)
            self.request("/api/benchmark", "{}", status=400)
            request.assert_not_called()

    def test_release_is_only_available_when_preloaded_at_startup(self):
        self.request("/api/release", status=404)
        self.request("/api/release?path=demo/handbook/suite.json", status=404)
        path = Path(__file__).resolve().parents[1] / "demo" / "handbook" / "suite.json"
        self.server.release = compare(path, include_inputs=True)
        self.addCleanup(delattr, self.server, "release")
        self.assertTrue(self.request("/api/options")["release"])
        report = self.request("/api/release")
        self.assertEqual(report, self.server.release)
        self.assertEqual(report["impact"][1]["document"], "artifact-retention.md")
        self.assertNotIn(str(path.parent), json.dumps(report))
        self.request("/api/release", '{"path":"other.json"}', status=404)

    def test_local_model_is_selected_at_server_start_and_opt_in_per_request(self):
        self.server.ollama = "test-model"
        self.addCleanup(delattr, self.server, "ollama")
        self.assertEqual(self.request("/api/options")["ollama"], "test-model")
        case = self.request("/api/cases")[0]
        with patch("ragdebug.ollama._chat") as chat:
            self.request("/api/diagnose", json.dumps({"case": case}))
            chat.assert_not_called()
            chat.return_value = '{"choice":2}'
            result = self.request("/api/diagnose", json.dumps({"case": case, "strategy": "ollama"}))
            self.assertEqual(result["planner_model"], "test-model")
            self.assertEqual(result["planner_calls"], 1)
            self.assertEqual(result["repairs"], [["reranking"]])
            chat.return_value = '{"choice":0}'
            comparison = self.request("/api/benchmark", '{"budget":1}')
            self.assertEqual(comparison[-1]["strategy"], "ollama")
            self.assertEqual(comparison[-1]["planner_calls"], 32)
            chat.side_effect = RuntimeError("Local model offline")
            self.request("/api/diagnose", json.dumps({"case": case, "generate": True}), status=503)
            chat.side_effect = None
            chat.return_value = '{"answer":"","source":0}'
            result = self.request("/api/diagnose", json.dumps({"case": case, "generate": True}))
            self.assertEqual(result["generator_calls"], 2)
            self.assertEqual(result["status"], "invalid_baseline")
            self.assertTrue(all(call.args[0]["model"] == "test-model" for call in chat.call_args_list))
