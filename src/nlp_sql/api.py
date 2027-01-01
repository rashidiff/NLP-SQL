"""Minimal JSON HTTP API for parse and explain endpoints."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from nlp_sql.conversation import ConversationContext
from nlp_sql.engine import NlpSqlEngine
from nlp_sql.executor import validate_row_limit


def handle_api_request(
    path: str, payload: Any, engine: NlpSqlEngine
) -> tuple[int, dict[str, Any]]:
    if not isinstance(payload, dict):
        return HTTPStatus.BAD_REQUEST, {
            "success": False,
            "error": {"code": "INVALID_REQUEST", "message": "Request body must be an object."},
        }
    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        return HTTPStatus.BAD_REQUEST, {
            "success": False,
            "error": {"code": "INVALID_REQUEST", "message": "Field 'query' is required."},
        }
    if path == "/parse":
        context = ConversationContext.from_history(payload.get("history"))
        return HTTPStatus.OK, engine.parse(query, conversation=context).to_dict()
    if path == "/explain":
        context = ConversationContext.from_history(payload.get("history"))
        return HTTPStatus.OK, engine.explain(query, conversation=context).to_dict()
    if path == "/execute":
        max_rows = payload.get("max_rows", 100)
        try:
            validate_row_limit(max_rows)
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {
                "success": False,
                "error": {"code": "INVALID_REQUEST", "message": str(exc)},
            }
        context = ConversationContext.from_history(payload.get("history"))
        return HTTPStatus.OK, engine.execute(
            query, max_rows=max_rows, conversation=context
        ).to_dict()
    return HTTPStatus.NOT_FOUND, {
        "success": False,
        "error": {"code": "NOT_FOUND", "message": "Endpoint not found."},
    }


class NlpSqlRequestHandler(BaseHTTPRequestHandler):
    engine = NlpSqlEngine()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            status_code = int(HTTPStatus.BAD_REQUEST)
            body = {
                "success": False,
                "error": {"code": "INVALID_JSON", "message": "Request body must be JSON."},
            }
        else:
            status_code, body = handle_api_request(self.path, payload, self.engine)

        response = json.dumps(body).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format: str, *args: object) -> None:
        return


def run(
    host: str = "127.0.0.1",
    port: int = 8000,
    use_housing: bool = True,
    db_path: Path = Path("data/housing.sqlite"),
) -> None:
    if use_housing:
        NlpSqlRequestHandler.engine = NlpSqlEngine.for_housing_dataset(db_path=db_path)
    server = HTTPServer((host, port), NlpSqlRequestHandler)
    server.serve_forever()
