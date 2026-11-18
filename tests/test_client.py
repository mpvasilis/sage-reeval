"""The real OpenAI-compatible client against a local stub server."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sage_reeval.client import ModelConfig, OpenAIChatModel, split_reasoning


@pytest.mark.parametrize(
    "content, reasoning, expected",
    [
        ("answer", "thought", ("answer", "thought")),
        ("<think>thought</think>\n\nanswer", "", ("answer", "thought")),
        ("thought</think>answer", "", ("answer", "thought")),  # template opened <think>
        ("<think>never closed", "", ("", "never closed")),
        (None, None, ("", "")),
    ],
)
def test_split_reasoning(content, reasoning, expected):
    assert split_reasoning(content, reasoning) == expected


class _Stub(BaseHTTPRequestHandler):
    requests: list[dict] = []
    statuses: list[int] = []

    def log_message(self, *args):  # silence the test output
        pass

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "stub", "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        status = type(self).statuses.pop(0) if type(self).statuses else 200
        if status != 200:
            self._send(status, {"error": {"message": "boom"}})
            return
        self._send(
            200,
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "\n\nfinal", "reasoning_content": "why"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
            },
        )


@pytest.fixture
def stub_server():
    _Stub.requests, _Stub.statuses = [], []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def _cfg(base_url: str, **kw) -> ModelConfig:
    return ModelConfig(
        name="stub",
        base_url=base_url,
        model="stub",
        sampling={"temperature": 1.0, "top_p": 0.95, "presence_penalty": 1.5},
        extra_body={"top_k": 20, "min_p": 0.0},
        max_retries=2,
        **kw,
    )


def test_request_shape_and_reasoning(stub_server):
    model = OpenAIChatModel(_cfg(stub_server))
    comp = asyncio.run(model.chat([{"role": "user", "content": "hi"}], seed=7, max_tokens=99))
    assert comp.content == "final"
    assert comp.reasoning == "why"
    assert comp.completion_tokens == 7 and comp.error is None
    body = _Stub.requests[0]
    assert body["seed"] == 7 and body["max_tokens"] == 99
    assert body["temperature"] == 1.0 and body["presence_penalty"] == 1.5
    assert body["top_k"] == 20 and body["min_p"] == 0.0  # extra_body is merged into the JSON


def test_retries_server_errors(stub_server, monkeypatch):
    monkeypatch.setattr("sage_reeval.client.asyncio.sleep", _no_sleep)
    _Stub.statuses = [503, 500]
    comp = asyncio.run(OpenAIChatModel(_cfg(stub_server)).chat([{"role": "user", "content": "hi"}]))
    assert comp.content == "final"
    assert len(_Stub.requests) == 3


def test_client_errors_are_not_retried(stub_server, monkeypatch):
    monkeypatch.setattr("sage_reeval.client.asyncio.sleep", _no_sleep)
    _Stub.statuses = [400]
    comp = asyncio.run(OpenAIChatModel(_cfg(stub_server)).chat([{"role": "user", "content": "hi"}]))
    assert comp.error and comp.error.startswith("HTTP 400")
    assert len(_Stub.requests) == 1


async def _no_sleep(_):
    return None
