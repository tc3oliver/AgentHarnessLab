"""A scripted, vLLM-shaped chat endpoint for capture checks. It is not a model. Standard library only.

OpenEnv's capture proxy trains only on an engine that returns token ids and logprobs (`return_token_ids`,
`logprobs`; vLLM served with `--return-tokens-as-token-ids --logprobs-mode processed_logprobs`). This server
answers like one, so that a rollout of a real harness (OpenCode, Pi) can run end to end with no GPU:

- `prompt_token_ids` at the top level, `choices[0].token_ids` and `choices[0].logprobs.content` aligned with
  them (`token_id:N` tokens). The logprobs scale with 1/temperature, as processed ones do (OpenEnv's probe
  checks that).
- A fake tokenizer that is prefix stable: a prompt is the concatenation of its messages' tokens, and the
  tokens of an assistant message are exactly the tokens the server returned for it. Turn k+1's prompt then
  extends turn k's prompt and completion, which is what stitches a rollout into one thread.
- What it says: a request with a tool manifest gets a `bash` call until the history holds a tool result
  (scenario `bash_then_done`, then "Done.") or for ever (`loop`). A request without tools (a session title,
  a summary) gets a short text. `requests` records what it was asked, so a check can count such calls.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "scripted/capture-model"
KEY = "scripted-key"
VOCAB = 50_000
OPEN, CLOSE = {"system": 1, "user": 2, "assistant": 3, "tool": 4}, 5
SCENARIOS = ("bash_then_done", "loop")


def word_ids(text: str) -> list[int]:
    return [10 + zlib.crc32(w.encode()) % VOCAB for w in re.findall(r"\S+|\s+", text)]


def canonical(message: dict[str, Any]) -> str:
    """What a message is tokenised from: its content and tool calls, whatever the client's formatting."""
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = content or ""
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments") or "{}"
        with contextlib.suppress(ValueError):
            raw = json.dumps(json.loads(raw) if isinstance(raw, str) else raw, sort_keys=True)
        text += f"<tool_call>{function.get('name')}({raw})</tool_call>"
    return text


def message_ids(message: dict[str, Any]) -> list[int]:
    return [OPEN.get(message.get("role", "user"), 2), *word_ids(canonical(message)), CLOSE]


def prompt_ids(messages: list[dict[str, Any]]) -> list[int]:
    """Every message, then the opening of the assistant's turn."""
    return [t for m in messages for t in message_ids(m)] + [OPEN["assistant"]]


def completion_ids(message: dict[str, Any]) -> list[int]:
    """The assistant's turn and its close: prompt_k + completion_k is then a prefix of prompt_k+1."""
    return message_ids(message)[1:]


def tool_call(body: dict[str, Any], command: str) -> dict[str, Any] | None:
    """A call of the shell tool, with every required argument filled in whatever the harness names them."""
    for tool in body.get("tools") or []:
        function = tool.get("function") or tool
        if function.get("name") in {"bash", "shell"}:
            required = (function.get("parameters") or {}).get("required", [])
            args = {name: command if name == "command" else "run a command" for name in required}
            args["command"] = command
            return {
                "id": f"call_{abs(hash(command)) % 10**6}",
                "type": "function",
                "function": {"name": function["name"], "arguments": json.dumps(args, sort_keys=True)},
            }
    return None


class ScriptedCaptureEndpoint:
    """`with ScriptedCaptureEndpoint("127.0.0.1") as e: e.url` (an OpenAI base URL ending in /v1)."""

    def __init__(self, host: str, scenario: str = "bash_then_done", command: str = "true") -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}")
        self.scenario, self.command = scenario, command
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None: ...

            def _json(self, status: int, body: object) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self) -> bool:
                if self.headers.get("Authorization") == f"Bearer {KEY}":
                    return True
                self._json(401, {"error": {"message": "unauthorized"}})
                return False

            def do_GET(self) -> None:
                if not self._authorized():
                    return
                if self.path.rstrip("/") in {"/v1/models", "/models"}:
                    self._json(200, {"object": "list", "data": [{"id": MODEL}]})
                elif self.path == "/version":
                    self._json(200, {"version": "scripted"})
                else:
                    self._json(404, {})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self._authorized():
                    return
                if not self.path.endswith("/chat/completions"):
                    return self._json(404, {"error": {"message": "only chat completions"}})
                if body.get("model") != MODEL:
                    return self._json(404, {"error": {"message": f"no model {body.get('model')}"}})
                status, payload = outer.answer(body)
                self._json(status, payload)

        self._server = ThreadingHTTPServer((host, 0), Handler)
        self.url = f"http://{host}:{self._server.server_address[1]}/v1"

    def answer(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        messages = body.get("messages") or []
        tools = bool(body.get("tools"))
        done = any(m.get("role") == "tool" for m in messages)
        call = tool_call(body, self.command) if tools and (self.scenario == "loop" or not done) else None
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None if call else ("Done." if tools else "Scripted title"),
        }
        if call:
            message["tool_calls"] = [call]
        with self._lock:
            self.requests.append(
                {
                    "n": len(self.requests) + 1,
                    "stream": bool(body.get("stream")),
                    "tools": tools,
                    "n_messages": len(messages),
                    "tool_results": sum(m.get("role") == "tool" for m in messages),
                    "temperature": body.get("temperature"),
                    "return_token_ids": bool(body.get("return_token_ids")),
                    "kind": "agent" if tools else "toolless",
                    "called_tool": bool(call),
                }
            )
        prompt = prompt_ids(messages)
        ids = completion_ids(message)
        temperature = float(body["temperature"]) if body.get("temperature") else 1.0
        content = []
        for token in ids:
            entry: dict[str, Any] = {
                "token": f"token_id:{token}",
                "logprob": -(0.05 + (token % 13) * 0.02) / temperature,
                "bytes": None,
            }
            if body.get("top_logprobs"):
                entry["top_logprobs"] = [
                    {
                        "token": f"token_id:{token + k}",
                        "logprob": -(6.75 * k) / temperature - 0.1,
                        "bytes": None,
                    }
                    for k in range(int(body["top_logprobs"]))
                ]
            content.append(entry)
        choice = {
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if call else "stop",
            "logprobs": {"content": content},
            "token_ids": ids,
        }
        usage = {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(ids),
            "total_tokens": len(prompt) + len(ids),
        }
        return 200, {
            "id": "scripted",
            "object": "chat.completion",
            "created": 0,
            "model": MODEL,
            "choices": [choice],
            "usage": usage,
            "prompt_token_ids": prompt,
        }

    def __enter__(self) -> ScriptedCaptureEndpoint:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *args: object) -> None:
        self._server.shutdown()
        self._server.server_close()
