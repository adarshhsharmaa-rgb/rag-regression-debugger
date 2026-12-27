"""Loopback viewer for examples, submitted JSON and an optional preloaded suite."""

import json
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from .benchmark import benchmark
from .examples import examples
from .ollama import OllamaPlanner, investigate
from .suite import compare

_ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
}
_STATIC = Path(__file__).with_name("static")
_MAX_BODY = 2_000_000
_SLOTS = BoundedSemaphore(3)
_MODEL_SLOT = BoundedSemaphore(1)


@lru_cache(maxsize=8)
def _benchmark(budget):
    return benchmark(budget)


def _respond(method: str, path: str, body: bytes = b"", *, ollama=None, release=None):
    url = urlsplit(path)
    if method == "GET":
        if url.path in _ASSETS:
            file, mime = _ASSETS[url.path]
            return mime, (_STATIC / file).read_bytes()
        if url.path == "/api/options":
            return "application/json", {"ollama": ollama, "release": release is not None}
        if url.path == "/api/release" and release is not None:
            return "application/json", release
        if url.path == "/api/cases":
            return "application/json", [
                {k: v for k, v in case.items() if k != "truth"} for case in examples()
            ]
        if url.path == "/api/benchmark":
            args = parse_qs(url.query)
            budget = int(args.get("budget", ["3"])[0])
            return "application/json", _benchmark(budget)
    if method == "POST" and url.path in ("/api/diagnose", "/api/benchmark"):
        params = json.loads(body)
        comparing = url.path == "/api/benchmark"
        allowed = {"budget"} if comparing else {"case", "strategy", "budget", "generate"}
        if not isinstance(params, dict) or set(params) - allowed or (not comparing and "case" not in params):
            raise ValueError("Invalid replay parameters")
        strategy = params.get("strategy", "guided")
        generate = params.get("generate", False)
        if type(generate) is not bool:
            raise ValueError("generate must be a boolean")
        live = comparing or generate or strategy == "ollama"
        if live and ollama is None:
            raise ValueError("Start the dashboard with --ollama MODEL to enable model inference")
        if live and not _MODEL_SLOT.acquire(blocking=False):
            raise RuntimeError("The local model is busy. Let the current replay finish.")
        try:
            if comparing:
                return "application/json", benchmark(params.get("budget", 3), OllamaPlanner(ollama))
            return "application/json", investigate(
                params["case"], budget=params.get("budget"),
                strategy="guided" if strategy == "ollama" else strategy,
                planner=OllamaPlanner(ollama) if strategy == "ollama" else None,
                generator_model=ollama if generate else None,
            )
        finally:
            if live:
                _MODEL_SLOT.release()
    raise FileNotFoundError


class Handler(BaseHTTPRequestHandler):
    server_version = "RAG-Debugger"
    timeout = 15

    def _reply(self, status: int, data, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", (
            "default-src 'self'; object-src 'none'; base-uri 'none'; "
            "frame-ancestors 'none'; form-action 'none'"
        ))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _handle(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        if host not in hosts or self.headers.get("Origin") not in (None, f"http://{host}"):
            return self._reply(403, {"error": "Local requests only"})
        limited = self.path.startswith("/api/")
        if limited and not _SLOTS.acquire(blocking=False):
            return self._reply(503, {"error": "All replay slots are busy. Retry shortly."})
        try:
            body = b""
            if self.command == "POST":
                if self.headers.get_content_type() != "application/json":
                    return self._reply(415, {"error": "Send a JSON request"})
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > _MAX_BODY:
                    return self._reply(413, {"error": "Provide a JSON document up to 2 MB"})
                body = self.rfile.read(length)
            mime, data = _respond(self.command, self.path, body,
                                  ollama=getattr(self.server, "ollama", None),
                                  release=getattr(self.server, "release", None))
            self._reply(HTTPStatus.OK, data, mime)
        except FileNotFoundError:
            self._reply(404, {"error": "Unknown resource"})
        except (ValueError, RecursionError) as exc:
            self._reply(400, {"error": str(exc)})
        except RuntimeError as exc:
            self._reply(503, {"error": str(exc)})
        except (ConnectionError, TimeoutError):
            pass
        finally:
            if limited:
                _SLOTS.release()

    do_GET = _handle
    do_POST = _handle


def serve(port: int = 8765, *, ollama: str | None = None, suite: Path | None = None) -> None:
    if not 0 <= port <= 65535:
        raise ValueError("Port must be between 0 and 65535")
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.ollama = OllamaPlanner(ollama).model if ollama is not None else None
        server.release = compare(suite, include_inputs=True) if suite is not None else None
        start = "#release" if server.release is not None else ""
        print(f"RAG Debugger running at http://127.0.0.1:{server.server_port}/{start}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
