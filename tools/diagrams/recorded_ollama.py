"""A stand-in Ollama for replayed demos: it knows the recorded models and answers nothing else.

    address = start(KIT / "recorded-models.json")      # "http://127.0.0.1:53412"

The golden judge asks Ollama for each model's digest (GET /api/tags) and keeps it in every
verdict, so its replies replay only for the very models that were recorded. This server gives
those digests and refuses every chat request: a reply missing from the recording fails at once
instead of calling a model.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class RecordedOllama(BaseHTTPRequestHandler):
    """GET /api/tags: the recorded models; anything else: an error."""

    def do_GET(self):
        if self.path == "/api/tags":
            self._answer(200, self.server.models)
        else:
            self._answer(404, {"error": f"not recorded: {self.path}"})

    def do_POST(self):
        self._answer(503, {"error": "this demo replays recorded replies: no model runs here"})

    def _answer(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass                                    # keep the demo output clean


def start(models_file):
    """
    Start the stand-in on a free port, in a background thread; return its address.

    Args:
        models_file: a JSON file in the shape of Ollama's /api/tags reply ({"models": [...]}).
    """
    server = HTTPServer(("127.0.0.1", 0), RecordedOllama)
    server.models = json.loads(open(models_file, encoding="utf-8").read())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()                       # a daemon thread ends with the drawing script
    return f"http://127.0.0.1:{server.server_port}"
