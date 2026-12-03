"""A pass-through HTTP proxy in front of an OpenAI-compatible endpoint that logs the timing of every request.

One JSON line per request: client address, start, first byte of the response body, first content token,
end, prompt and completion tokens (from the response `usage` when present) and the number of streamed
chunks. Request and response bodies are never written; the `Authorization` header is forwarded, not logged.

Only inference paths are forwarded (`ALLOWED_PATHS`); anything else gets 403 and is logged. The proxy
listens where agent sandboxes can reach it, and agents hold the endpoint key (Harbor passes it into the
trial), so it must not pass on server administration such as `/v1/load_lora_adapter`, nor vLLM's
unauthenticated non-`/v1` routes.

Run: `python -m agent_harness_lab.monitoring.proxy --listen 127.0.0.1:8100 --listen 172.17.0.1:8100
--upstream http://127.0.0.1:8110 --log requests.jsonl` (needs the `monitor` extra).

`--upstream` may be repeated to serve one evaluation from several engines (for example one vLLM per GPU).
Routing is sticky per client IP, so a trial keeps hitting the same engine and its prefix cache: a client's
first inference request goes to the upstream with the fewest sticky clients seen in the last
`ACTIVE_WINDOW_S` (agents sit in tool calls, so in-flight alone is usually tied), then the fewest requests in
flight, then the lowest index. The choice is remembered in an LRU mapping of `MAX_STICKY_CLIENTS` entries.
The key is the source IP; a reused IP after a subnet rotation just lands on the same or a fresh pick, which
is harmless. Other paths (`/v1/models`, ...) use the client's upstream if it has one, else the same pick,
without remembering.

A connection error is logged and answered with 502; the request is never retried on another upstream, as
it may not be idempotent. The upstream is then marked unhealthy for `UNHEALTHY_S` and skipped for new
clients while any other upstream is healthy, and the failing client's mapping is dropped. Each log record
carries `upstream` (its URL) and `upstream_in_flight_at_start` next to the global `in_flight_at_start`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from aiohttp import ClientConnectionError, ClientSession, ClientTimeout, web

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "content-encoding",
}


ALLOWED_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/models",
        "/health",
        "/version",
    }
)


STICKY_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses"})
MAX_STICKY_CLIENTS = 4096
ACTIVE_WINDOW_S = 600.0
UNHEALTHY_S = 30.0


class StreamStats:
    """Reads an SSE or JSON response body incrementally for usage and the first content token."""

    def __init__(self) -> None:
        self.buffer = b""
        self.chunks = 0
        self.first_token: float | None = None
        self.usage: dict[str, Any] | None = None
        self.finish_reason: str | None = None

    def feed(self, data: bytes, now: float) -> None:
        self.buffer += data
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            self._line(line.strip(), now)

    def finish(self, now: float, sse: bool) -> None:
        rest, self.buffer = self.buffer.strip(), b""
        if sse:
            self._line(rest, now)
        elif rest:
            self._json(rest, now, streamed=False)

    def _line(self, line: bytes, now: float) -> None:
        if line.startswith(b"data:"):
            payload = line[5:].strip()
            if payload and payload != b"[DONE]":
                self._json(payload, now, streamed=True)

    def _json(self, payload: bytes, now: float, streamed: bool) -> None:
        try:
            body = json.loads(payload)
        except ValueError:
            return
        if not isinstance(body, dict):
            return
        if streamed:
            self.chunks += 1
        if isinstance(body.get("usage"), dict):
            self.usage = body["usage"]
        for choice in body.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            part = choice.get("delta") if streamed else choice.get("message")
            if isinstance(part, dict) and self.first_token is None and _has_output(part):
                self.first_token = now
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]


def _has_output(part: dict[str, Any]) -> bool:
    return bool(
        part.get("content")
        or part.get("reasoning_content")
        or part.get("reasoning")
        or part.get("tool_calls")
    )


class Proxy:
    def __init__(
        self,
        upstream: str | list[str],
        log: Path,
        allowed_paths: frozenset[str] = ALLOWED_PATHS,
        max_sticky: int = MAX_STICKY_CLIENTS,
    ) -> None:
        urls = [upstream] if isinstance(upstream, str) else upstream
        if not urls:
            raise ValueError("at least one upstream is required")
        self.upstreams = [u.rstrip("/") for u in urls]
        self.upstream_in_flight = [0] * len(self.upstreams)
        self.sticky: OrderedDict[str | None, tuple[int, float]] = (
            OrderedDict()
        )  # client -> (index, last seen)
        self.unhealthy_until = [0.0] * len(self.upstreams)
        self.clock = time.monotonic
        self.max_sticky = max_sticky
        self.allowed_paths = allowed_paths
        self.log = log.open("a", encoding="utf-8")
        self.in_flight = 0
        self.session: ClientSession | None = None

    def pick_upstream(self, client: str | None, remember: bool) -> int:
        """The client's remembered upstream, else the least loaded healthy one (see the module docstring)."""
        now = self.clock()
        entry = self.sticky.get(client)
        if entry is not None:
            self.sticky[client] = (entry[0], now)
            self.sticky.move_to_end(client)
            return entry[0]
        active = [0] * len(self.upstreams)
        for index, seen in self.sticky.values():
            if now - seen <= ACTIVE_WINDOW_S:
                active[index] += 1
        candidates = [i for i in range(len(self.upstreams)) if self.unhealthy_until[i] <= now]
        index = min(
            candidates or range(len(self.upstreams)),
            key=lambda i: (active[i], self.upstream_in_flight[i], i),
        )
        if remember:
            self.sticky[client] = (index, now)
            if len(self.sticky) > self.max_sticky:
                self.sticky.popitem(last=False)
        return index

    def mark_failed(self, client: str | None, index: int) -> None:
        self.unhealthy_until[index] = self.clock() + UNHEALTHY_S
        entry = self.sticky.get(client)
        if entry is not None and entry[0] == index:
            del self.sticky[client]

    async def start(self, app: web.Application) -> None:
        self.session = ClientSession(timeout=ClientTimeout(total=None, sock_read=3600), auto_decompress=False)

    async def stop(self, app: web.Application) -> None:
        if self.session is not None:
            await self.session.close()
        self.log.close()

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if self.session is None:
            raise RuntimeError("proxy not started")
        start = time.time()
        if request.path not in self.allowed_paths:
            self.log.write(
                json.dumps(
                    {
                        "client": request.remote,
                        "method": request.method,
                        "path": request.path,
                        "start": start,
                        "status": 403,
                        "error": "path not allowed",
                    }
                )
                + "\n"
            )
            self.log.flush()
            return web.Response(status=403, text="path not allowed by the monitoring proxy")
        body = await request.read()
        model = stream = None
        if request.content_type == "application/json" and body:
            try:
                parsed = json.loads(body)
                model, stream = parsed.get("model"), parsed.get("stream")
            except (ValueError, AttributeError):
                pass
        index = self.pick_upstream(request.remote, request.path in STICKY_PATHS)
        self.in_flight += 1
        self.upstream_in_flight[index] += 1
        record: dict[str, Any] = {
            "client": request.remote,
            "method": request.method,
            "path": request.path,
            "model": model,
            "stream": stream,
            "start": start,
            "upstream": self.upstreams[index],
            "in_flight_at_start": self.in_flight,
            "upstream_in_flight_at_start": self.upstream_in_flight[index],
        }
        # Ask for an uncompressed body: the proxy parses it, and drops Content-Encoding on the way back.
        # Removing the client's header is not enough: aiohttp would then send its default "gzip, deflate".
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP and k.lower() != "accept-encoding"
        }
        headers["Accept-Encoding"] = "identity"
        stats = StreamStats()
        response: web.StreamResponse | None = None
        try:
            async with self.session.request(
                request.method, self.upstreams[index] + request.path_qs, headers=headers, data=body
            ) as upstream:
                response = web.StreamResponse(
                    status=upstream.status,
                    headers={k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP},
                )
                await response.prepare(request)
                record["status"] = upstream.status
                sse = upstream.content_type == "text/event-stream"
                async for data in upstream.content.iter_any():
                    now = time.time()
                    record.setdefault("first_byte", now)
                    if sse:
                        stats.feed(data, now)
                    else:
                        stats.buffer += data
                    await response.write(data)
                stats.finish(time.time(), sse)
                await response.write_eof()
        except (ConnectionResetError, asyncio.CancelledError) as exc:
            record["error"] = type(exc).__name__
            raise
        except Exception as exc:
            if response is None and isinstance(exc, ClientConnectionError):
                self.mark_failed(request.remote, index)
            record["error"] = f"{type(exc).__name__}: {exc}"[:300]
            if response is not None:
                raise  # headers sent: drop the connection so the client sees a broken stream, not a 200
            response = web.Response(status=502, text="upstream error")
        finally:
            self.in_flight -= 1
            self.upstream_in_flight[index] -= 1
            usage = stats.usage or {}
            details = usage.get("prompt_tokens_details") or {}
            record.update(
                end=time.time(),
                first_token=stats.first_token,
                chunks=stats.chunks,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cached_tokens=details.get("cached_tokens") if isinstance(details, dict) else None,
                finish_reason=stats.finish_reason,
            )
            self.log.write(json.dumps(record) + "\n")
            self.log.flush()
        return response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listen", action="append", required=True, help="host:port; repeatable")
    parser.add_argument("--upstream", action="append", required=True, help="base URL; repeatable")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    proxy = Proxy(args.upstream, args.log)
    app = web.Application(client_max_size=256 * 1024**2)
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.stop)
    app.router.add_route("*", "/{tail:.*}", proxy.handle)

    async def serve() -> None:
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        for item in args.listen:
            host, port = item.rsplit(":", 1)
            await web.TCPSite(runner, host, int(port)).start()
        await asyncio.Event().wait()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
