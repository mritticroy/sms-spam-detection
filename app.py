"""Zero-dependency HTTP server for the SMS Spam Detection web app & API."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.data import PROJECT_ROOT
from src.predict import SpamClassifier
from src.train import DEFAULT_MODEL_PATH, train_and_save

STATIC_DIR = PROJECT_ROOT / "static"
MAX_BODY_BYTES = 1_000_000  # 1 MB request limit
MAX_BATCH_SIZE = 200


class SpamHTTPServer(ThreadingHTTPServer):
    """HTTP server holding a shared SpamClassifier instance."""

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[SimpleHTTPRequestHandler],
        classifier: SpamClassifier,
    ) -> None:
        self.classifier = classifier
        super().__init__(server_address, handler_class)


class SpamRequestHandler(SimpleHTTPRequestHandler):
    """Serves the static frontend and JSON API endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    @property
    def classifier(self) -> SpamClassifier:
        return self.server.classifier  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[http] {self.address_string()} - {format % args}")

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Request body must be between 1 and {MAX_BODY_BYTES} bytes.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Body must be valid UTF-8 JSON.") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON payload must be an object.")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "model_name": self.classifier.model_name,
                    "trained_at": self.classifier.trained_at,
                }
            )
            return

        if parsed.path == "/api/metrics":
            self._send_json(self.classifier.load_metrics())
            return

        if parsed.path == "/":
            self.path = "/index.html"

        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            self._handle_predict()
            return
        if parsed.path == "/api/batch":
            self._handle_batch()
            return
        self._send_json({"error": "Endpoint not found."}, HTTPStatus.NOT_FOUND)

    def _handle_predict(self) -> None:
        try:
            data = self._read_json_body()
            message = data.get("message", "")
            if not isinstance(message, str) or not message.strip():
                raise ValueError("Please provide a non-empty 'message' string.")
            result = self.classifier.predict(message)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self._send_json(result)

    def _handle_batch(self) -> None:
        try:
            data = self._read_json_body()
            messages = data.get("messages", [])
            if not isinstance(messages, list):
                raise ValueError("'messages' must be a list of strings.")
            cleaned = [str(m).strip() for m in messages if isinstance(m, str) and m.strip()]
            if not cleaned:
                raise ValueError("Provide at least one non-empty SMS message.")
            if len(cleaned) > MAX_BATCH_SIZE:
                raise ValueError(f"Batch size exceeds maximum of {MAX_BATCH_SIZE} messages.")
            results = self.classifier.predict_batch(cleaned)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        spam_count = sum(1 for r in results if r["is_spam"])
        self._send_json(
            {
                "total": len(results),
                "spam_count": spam_count,
                "ham_count": len(results) - spam_count,
                "results": results,
            }
        )


def create_server(host: str = "127.0.0.1", port: int = 8000) -> SpamHTTPServer:
    if not DEFAULT_MODEL_PATH.exists():
        print("No trained model found. Training model before starting server...")
        train_and_save()
    classifier = SpamClassifier()
    return SpamHTTPServer((host, port), SpamRequestHandler, classifier)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SMS Spam Detection web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    print(f"SMS Spam Detection web app running at http://{args.host}:{args.port}")
    print(f"Loaded model: {server.classifier.model_name}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
