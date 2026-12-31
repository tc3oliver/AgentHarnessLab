import json
from pathlib import Path

import pytest

from agent_harness_lab.monitoring import perf, sampler

pytest.importorskip("aiohttp")
from agent_harness_lab.monitoring.proxy import StreamStats


def test_stream_stats_reads_sse_usage_and_first_token():
    stats = StreamStats()
    chunk = lambda body: b"data: " + json.dumps(body).encode() + b"\n\n"  # noqa: E731
    stats.feed(chunk({"choices": [{"delta": {"role": "assistant"}}]}), 1.0)
    stats.feed(chunk({"choices": [{"delta": {"content": "hi"}}]})[:10], 2.0)  # split across reads
    stats.feed(chunk({"choices": [{"delta": {"content": "hi"}}]})[10:], 2.5)
    stats.feed(
        chunk(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }
        ),
        3.0,
    )
    stats.feed(b"data: [DONE]\n\n", 3.1)
    stats.finish(3.2, sse=True)
    assert stats.first_token == 2.5
    assert stats.usage == {"prompt_tokens": 7, "completion_tokens": 3}
    assert stats.finish_reason == "stop"
    assert stats.chunks == 3


def test_stream_stats_reads_plain_json():
    stats = StreamStats()
    body = {
        "choices": [{"message": {"tool_calls": [{}]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 1},
    }
    stats.buffer = json.dumps(body, indent=1).encode()
    stats.finish(5.0, sse=False)
    assert (
        stats.first_token == 5.0
        and stats.finish_reason == "tool_calls"
        and stats.usage == {"prompt_tokens": 1}
    )


def test_parse_metrics_sums_labels_and_keeps_known_names():
    text = (
        '# HELP x\nvllm:num_requests_running{model_name="a"} 2.0\n'
        'vllm:num_requests_running{model_name="b"} 1\n'
        'vllm:kv_cache_usage_perc{model_name="a"} 0.25\nvllm:e2e_request_latency_seconds_bucket{le="1"} 3\n'
    )
    assert sampler.parse_metrics(text) == {"num_requests_running": 3.0, "kv_cache_usage_perc": 0.25}


def test_union_of_intervals():
    assert perf._union([(0, 2), (1, 3), (5, 6), (5.5, 5.7)]) == pytest.approx(4.0)


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_analyse_attributes_requests_to_trials(tmp_path):
    trial_dir = tmp_path / "run" / "harbor" / "pi-attempt1" / "task-a__abc"
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "task-a__ABC",
                "task_name": "ds/task-a",
                "started_at": "2026-01-01T00:00:00Z",
                "finished_at": "2026-01-01T00:01:40Z",
                "environment_setup": {
                    "started_at": "2026-01-01T00:00:00Z",
                    "finished_at": "2026-01-01T00:00:02Z",
                },
                "agent_execution": {
                    "started_at": "2026-01-01T00:00:02Z",
                    "finished_at": "2026-01-01T00:01:32Z",
                },
                "verifier": {"started_at": "2026-01-01T00:01:32Z", "finished_at": "2026-01-01T00:01:40Z"},
            }
        )
    )
    t0 = perf._ts("2026-01-01T00:00:00Z")
    samples = _write(
        tmp_path / "s.jsonl",
        [
            {
                "kind": "container",
                "t": t0 + 1,
                "event": "seen",
                "id": "c1",
                "name": "task-a__abc-main-1",
                "ip": "10.0.0.5",
            },
            {"kind": "engine", "t": t0 + 10, "num_requests_running": 1, "kv_cache_usage_perc": 0.1},
            {
                "kind": "container",
                "t": t0 + 99,
                "event": "gone",
                "id": "c1",
                "name": "task-a__abc-main-1",
                "ip": "10.0.0.5",
            },
            {
                "kind": "container",
                "t": t0 + 200,
                "event": "seen",
                "id": "c2",
                "name": "other",
                "ip": "10.0.0.5",
            },
        ],
    )
    requests = _write(
        tmp_path / "r.jsonl",
        [
            {
                "client": "10.0.0.5",
                "path": "/v1/chat/completions",
                "start": t0 + 5,
                "first_token": t0 + 6,
                "end": t0 + 16,
                "prompt_tokens": 100,
                "completion_tokens": 200,
                "status": 200,
            },
            {
                "client": "10.0.0.5",
                "path": "/v1/chat/completions",
                "start": t0 + 20,
                "first_token": t0 + 21,
                "end": t0 + 30,
                "prompt_tokens": 300,
                "completion_tokens": 50,
                "status": 200,
            },
            {"client": "10.0.0.5", "path": "/v1/chat/completions", "start": t0 + 210, "end": t0 + 211},
            {"client": "10.0.0.5", "path": "/v1/models", "start": t0 + 3, "end": t0 + 3.1},
        ],
    )
    [row] = perf.analyse(tmp_path / "run", requests, samples)
    assert (row.requests, row.prompt_tokens, row.completion_tokens, row.max_prompt_tokens) == (
        2,
        400,
        250,
        300,
    )
    assert row.model_s == pytest.approx(21.0)
    assert row.agent_s == pytest.approx(90.0) and row.harness_s == pytest.approx(69.0)
    assert row.setup_s == pytest.approx(2.0) and row.verifier_s == pytest.approx(8.0)
    assert row.request_rows[0]["decode_tok_s"] == pytest.approx(20.0)
    assert row.request_rows[0]["kv_cache_usage"] == 0.1


def test_a_missing_token_count_is_unknown_and_not_zero():
    known = {"status": 200, "prompt_tokens": 100, "completion_tokens": 5}
    cut_off = {"status": 200, "prompt_tokens": None, "completion_tokens": None, "error": "CancelledError"}
    refused = {"status": 400}
    assert perf.token_counts([known, refused], "prompt_tokens") == [100, 0]
    assert perf.token_counts([known, cut_off], "prompt_tokens") is None
    assert perf.token_counts([known, {"status": 502}], "prompt_tokens") is None
    assert perf.token_counts([], "prompt_tokens") == []
    assert perf.without_usage([known, refused, cut_off, {"status": 502}]) == 2


@pytest.mark.parametrize("cut_off", [False, True])
def test_trial_tokens_are_unknown_when_a_request_has_no_usage(tmp_path, cut_off):
    trial = tmp_path / "run" / "harbor" / "job" / "t"
    trial.mkdir(parents=True)
    times = {"started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:02:00Z"}
    (trial / "result.json").write_text(json.dumps({"trial_name": "t__a", "task_name": "x/t", **times}))
    t0 = perf._ts("2026-01-01T00:00:00Z")
    seen = {"kind": "container", "t": t0, "event": "seen", "id": "c", "name": "t__a-main-1", "ip": "10.0.0.5"}
    base = {"client": "10.0.0.5", "path": "/v1/chat/completions", "status": 200}
    rows = [{**base, "start": t0 + 1, "end": t0 + 2, "prompt_tokens": 7, "completion_tokens": 3}]
    if cut_off:
        rows.append({**base, "start": t0 + 3, "end": t0 + 4, "error": "CancelledError"})
    samples, requests = _write(tmp_path / "s.jsonl", [seen]), _write(tmp_path / "r.jsonl", rows)
    [row] = perf.analyse(tmp_path / "run", requests, samples)
    tokens = (row.prompt_tokens, row.completion_tokens, row.max_prompt_tokens, row.requests_without_usage)
    assert tokens == ((None, None, None, 1) if cut_off else (7, 3, 7, 0))
    assert row.cached_tokens is None  # the engine reported none
    [unmatched] = perf.analyse(tmp_path / "run", _write(tmp_path / "e.jsonl", []), samples)
    assert unmatched.requests == 0 and unmatched.prompt_tokens is None


def test_proxy_forwards_streams_and_asks_for_identity_encoding(tmp_path):
    import asyncio

    from aiohttp import ClientSession, web

    from agent_harness_lab.monitoring.proxy import Proxy

    seen: dict[str, str] = {}

    async def upstream(request: web.Request) -> web.StreamResponse:
        seen.update(request.headers)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for body in (
            {"choices": [{"delta": {"content": "hi"}}]},
            {"choices": [], "usage": {"completion_tokens": 1}},
        ):
            await response.write(b"data: " + json.dumps(body).encode() + b"\n\n")
        await response.write(b"data: [DONE]\n\n")
        return response

    async def main() -> bytes:
        up = web.Application()
        up.router.add_post("/v1/chat/completions", upstream)
        up_runner = web.AppRunner(up)
        await up_runner.setup()
        up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
        await up_site.start()
        port = up_runner.addresses[0][1]
        proxy = Proxy(f"http://127.0.0.1:{port}", tmp_path / "log.jsonl")
        app = web.Application()
        app.on_startup.append(proxy.start)
        app.on_cleanup.append(proxy.stop)
        app.router.add_route("*", "/{tail:.*}", proxy.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        proxy_port = runner.addresses[0][1]
        async with (
            ClientSession() as client,
            client.post(
                f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
                json={"model": "m", "stream": True},
                headers={"Authorization": "Bearer secret-token", "Accept-Encoding": "gzip"},
            ) as resp,
        ):
            body = await resp.read()
        await runner.cleanup()
        await up_runner.cleanup()
        return body

    body = asyncio.run(main())
    assert b"[DONE]" in body
    assert seen["Accept-Encoding"] == "identity"
    assert seen["Authorization"] == "Bearer secret-token"
    [record] = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert record["completion_tokens"] == 1 and record["first_token"] is not None
    assert "secret-token" not in (tmp_path / "log.jsonl").read_text()


def test_proxy_refuses_paths_outside_the_allowlist(tmp_path):
    import asyncio

    from aiohttp import ClientSession, web

    from agent_harness_lab.monitoring.proxy import Proxy

    hits: list[str] = []

    async def upstream(request: web.Request) -> web.Response:
        hits.append(request.path)
        return web.json_response({"data": []})

    async def main() -> list[int]:
        up = web.Application()
        up.router.add_route("*", "/{tail:.*}", upstream)
        up_runner = web.AppRunner(up)
        await up_runner.setup()
        await web.TCPSite(up_runner, "127.0.0.1", 0).start()
        proxy = Proxy(f"http://127.0.0.1:{up_runner.addresses[0][1]}", tmp_path / "log.jsonl")
        app = web.Application()
        app.on_startup.append(proxy.start)
        app.on_cleanup.append(proxy.stop)
        app.router.add_route("*", "/{tail:.*}", proxy.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        base = f"http://127.0.0.1:{runner.addresses[0][1]}"
        statuses = []
        async with ClientSession() as client:
            for method, path in [
                ("GET", "/v1/models"),
                ("POST", "/v1/load_lora_adapter"),
                ("POST", "/v1/unload_lora_adapter"),
                ("POST", "/collective_rpc"),
                ("GET", "/server_info"),
                ("POST", "/v1/models/../load_lora_adapter"),
            ]:
                async with client.request(method, base + path, json={}) as resp:
                    statuses.append(resp.status)
        await runner.cleanup()
        await up_runner.cleanup()
        return statuses

    assert asyncio.run(main()) == [200, 403, 403, 403, 403, 403]
    assert hits == ["/v1/models"]
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [r["status"] for r in log].count(403) == 5


def _run_proxy_with_upstreams(tmp_path, n_upstreams, scenario, **proxy_kwargs):
    """Start `n_upstreams` fake upstreams and a Proxy, run `scenario(...)` and return its result."""
    import asyncio

    from aiohttp import web

    from agent_harness_lab.monitoring.proxy import Proxy

    hits: list[list[str]] = [[] for _ in range(n_upstreams)]
    gates: list[asyncio.Event] = []

    async def main():
        runners, urls = [], []
        for i in range(n_upstreams):
            gate = asyncio.Event()
            gate.set()
            gates.append(gate)

            async def handler(request: web.Request, i: int = i) -> web.StreamResponse:
                hits[i].append(request.path)
                if request.headers.get("X-Stream"):
                    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await response.prepare(request)
                    first = {"choices": [{"delta": {"content": f"u{i}"}}]}
                    await response.write(b"data: " + json.dumps(first).encode() + b"\n\n")
                    await gates[i].wait()
                    await response.write(b'data: {"choices": [], "usage": {"completion_tokens": 2}}\n\n')
                    await response.write(b"data: [DONE]\n\n")
                    return response
                await gates[i].wait()
                return web.json_response({"upstream": i})

            up = web.Application()
            up.router.add_route("*", "/{tail:.*}", handler)
            runner = web.AppRunner(up)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            runners.append(runner)
            urls.append(f"http://127.0.0.1:{runner.addresses[0][1]}")
        proxy = Proxy(urls if n_upstreams > 1 else urls[0], tmp_path / "log.jsonl", **proxy_kwargs)
        app = web.Application()
        app.on_startup.append(proxy.start)
        app.on_cleanup.append(proxy.stop)
        app.router.add_route("*", "/{tail:.*}", proxy.handle)
        front = web.AppRunner(app)
        await front.setup()
        await web.TCPSite(front, "127.0.0.1", 0).start()
        try:
            result = await scenario(f"http://127.0.0.1:{front.addresses[0][1]}", hits, gates, urls, proxy)
        finally:
            for gate in gates:
                gate.set()
            await front.cleanup()
            for runner in runners:
                await runner.cleanup()
        return result

    return asyncio.run(main())


def _log(tmp_path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]


def test_proxy_single_upstream_logs_upstream_fields(tmp_path):
    from aiohttp import ClientSession

    async def scenario(base, hits, gates, urls, proxy):
        async with ClientSession() as client:
            for _ in range(2):
                async with client.post(base + "/v1/chat/completions", json={"model": "m"}) as resp:
                    assert resp.status == 200
        return urls

    urls = _run_proxy_with_upstreams(tmp_path, 1, scenario)
    log = _log(tmp_path)
    assert [r["upstream"] for r in log] == [urls[0]] * 2
    assert all(r["in_flight_at_start"] == 1 and r["upstream_in_flight_at_start"] == 1 for r in log)


def test_proxy_sticky_per_client_and_least_in_flight(tmp_path):
    from aiohttp import ClientSession, TCPConnector

    async def scenario(base, hits, gates, urls, proxy):
        async def call(ip):
            async with (
                ClientSession(connector=TCPConnector(local_addr=(ip, 0))) as client,
                client.post(base + "/v1/chat/completions", json={"model": "m"}) as resp,
            ):
                return (await resp.json())["upstream"]

        # Client A (127.0.0.2) lands on upstream 0 (tie -> lowest index) and is held in flight.
        gates[0].clear()
        task_a = asyncio.ensure_future(call("127.0.0.2"))
        while not hits[0]:
            await asyncio.sleep(0.01)
        # Client B (127.0.0.3) picks the idle upstream 1.
        assert await call("127.0.0.3") == 1
        gates[0].set()
        assert await task_a == 0
        # Both stay put on repeat requests, even though upstream loads are now equal.
        assert await call("127.0.0.3") == 1
        assert await call("127.0.0.2") == 0
        # /v1/models from a fresh client is not remembered.
        async with (
            ClientSession(connector=TCPConnector(local_addr=("127.0.0.4", 0))) as client,
            client.get(base + "/v1/models") as resp,
        ):
            assert resp.status == 200
        assert set(proxy.sticky) == {"127.0.0.2", "127.0.0.3"}
        return urls

    import asyncio

    urls = _run_proxy_with_upstreams(tmp_path, 2, scenario)
    log = [r for r in _log(tmp_path) if r["path"] == "/v1/chat/completions"]
    by_client = {}
    for r in log:
        by_client.setdefault(r["client"], set()).add(r["upstream"])
    assert by_client == {"127.0.0.2": {urls[0]}, "127.0.0.3": {urls[1]}}
    assert all(r["in_flight_at_start"] >= r["upstream_in_flight_at_start"] >= 1 for r in log)
    assert any(r["in_flight_at_start"] == 2 and r["upstream_in_flight_at_start"] == 1 for r in log)


def test_proxy_sticky_mapping_is_lru_bounded(tmp_path):
    from aiohttp import ClientSession, TCPConnector

    async def scenario(base, hits, gates, urls, proxy):
        for ip in ("127.0.0.2", "127.0.0.3", "127.0.0.2", "127.0.0.4"):
            async with (
                ClientSession(connector=TCPConnector(local_addr=(ip, 0))) as client,
                client.post(base + "/v1/chat/completions", json={"model": "m"}) as resp,
            ):
                assert resp.status == 200
        # .2 was touched again, so .3 is the least recently used and was evicted.
        return list(proxy.sticky)

    assert _run_proxy_with_upstreams(tmp_path, 2, scenario, max_sticky=2) == ["127.0.0.2", "127.0.0.4"]


def test_proxy_connection_error_is_502_without_retry(tmp_path):
    import asyncio

    from aiohttp import ClientSession, web

    from agent_harness_lab.monitoring.proxy import Proxy

    async def ok(request: web.Request) -> web.Response:
        return web.json_response({})

    async def main() -> int:
        up = web.Application()
        up.router.add_route("*", "/{tail:.*}", ok)
        runner = web.AppRunner(up)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        live = f"http://127.0.0.1:{runner.addresses[0][1]}"
        proxy = Proxy(["http://127.0.0.1:1", live], tmp_path / "log.jsonl")
        app = web.Application()
        app.on_startup.append(proxy.start)
        app.on_cleanup.append(proxy.stop)
        app.router.add_route("*", "/{tail:.*}", proxy.handle)
        front = web.AppRunner(app)
        await front.setup()
        await web.TCPSite(front, "127.0.0.1", 0).start()
        async with (
            ClientSession() as client,
            client.post(f"http://127.0.0.1:{front.addresses[0][1]}/v1/chat/completions", json={}) as resp,
        ):
            status = resp.status
        await front.cleanup()
        await runner.cleanup()
        return status

    assert asyncio.run(main()) == 502
    [record] = _log(tmp_path)
    assert record["upstream"] == "http://127.0.0.1:1" and "error" in record


def _client(ip):
    from aiohttp import ClientSession, TCPConnector

    return ClientSession(connector=TCPConnector(local_addr=(ip, 0)))


async def _wait_for(predicate, timeout=3.0):
    import asyncio

    for _ in range(int(timeout / 0.01)):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


def test_proxy_dead_upstream_is_skipped_and_failed_client_is_not_pinned(tmp_path):
    import asyncio

    from aiohttp import web

    from agent_harness_lab.monitoring.proxy import Proxy

    async def ok(request: web.Request) -> web.Response:
        return web.json_response({})

    async def main() -> tuple[list[int], dict]:
        up = web.Application()
        up.router.add_route("*", "/{tail:.*}", ok)
        runner = web.AppRunner(up)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        live = f"http://127.0.0.1:{runner.addresses[0][1]}"
        proxy = Proxy(["http://127.0.0.1:1", live], tmp_path / "log.jsonl")
        app = web.Application()
        app.on_startup.append(proxy.start)
        app.on_cleanup.append(proxy.stop)
        app.router.add_route("*", "/{tail:.*}", proxy.handle)
        front = web.AppRunner(app)
        await front.setup()
        await web.TCPSite(front, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{front.addresses[0][1]}/v1/chat/completions"
        statuses = []
        for ip in ("127.0.0.2", "127.0.0.2", "127.0.0.3", "127.0.0.4"):
            async with _client(ip) as client, client.post(url, json={}) as resp:
                statuses.append(resp.status)
        sticky = {k: v[0] for k, v in proxy.sticky.items()}
        # After the unhealthy window the dead upstream is a candidate again.
        later = proxy.clock() + 31
        proxy.clock = lambda: later
        index = proxy.pick_upstream("127.0.0.9", remember=False)
        await front.cleanup()
        await runner.cleanup()
        return statuses, {"sticky": sticky, "after_window": index}

    statuses, info = asyncio.run(main())
    # First request hits the dead upstream (502, no retry); everything after goes to the live one.
    assert statuses == [502, 200, 200, 200]
    assert info["sticky"] == {"127.0.0.2": 1, "127.0.0.3": 1, "127.0.0.4": 1}
    assert info["after_window"] == 0
    log = _log(tmp_path)
    assert [r["status"] for r in log if "status" in r] == [200, 200, 200]
    assert "error" in log[0] and log[0]["upstream"] == "http://127.0.0.1:1"


def test_proxy_balances_by_active_sticky_clients_before_in_flight():
    from agent_harness_lab.monitoring.proxy import ACTIVE_WINDOW_S, Proxy

    proxy = Proxy(["http://a", "http://b"], Path("/dev/null"))
    now = [1000.0]
    proxy.clock = lambda: now[0]
    # Nothing is in flight anywhere (agents sit in tool calls), yet clients still alternate.
    picks = [proxy.pick_upstream(f"10.0.0.{i}", remember=True) for i in range(6)]
    assert picks == [0, 1, 0, 1, 0, 1]
    # In-flight breaks ties only.
    proxy.upstream_in_flight[1] = 1
    assert proxy.pick_upstream("10.0.1.1", remember=False) == 0
    # Clients idle for more than the window stop counting: upstream 1's clients age out.
    now[0] += ACTIVE_WINDOW_S / 2
    for i in (0, 2, 4):
        proxy.pick_upstream(f"10.0.0.{i}", remember=True)  # refresh upstream 0's clients
    now[0] += ACTIVE_WINDOW_S / 2 + 1
    proxy.upstream_in_flight[1] = 0
    assert proxy.pick_upstream("10.0.2.1", remember=False) == 1


def test_proxy_handles_missing_client_address():
    from agent_harness_lab.monitoring.proxy import Proxy

    proxy = Proxy(["http://a", "http://b"], Path("/dev/null"))
    assert proxy.pick_upstream(None, remember=True) == 0
    assert proxy.pick_upstream(None, remember=True) == 0
    assert proxy.pick_upstream("10.0.0.1", remember=True) == 1


def test_proxy_streams_sse_through_two_upstreams(tmp_path):
    async def scenario(base, hits, gates, urls, proxy):
        bodies = {}
        for ip in ("127.0.0.2", "127.0.0.3"):
            async with (
                _client(ip) as client,
                client.post(
                    base + "/v1/chat/completions", json={"stream": True}, headers={"X-Stream": "1"}
                ) as resp,
            ):
                bodies[ip] = await resp.read()
        return bodies

    bodies = _run_proxy_with_upstreams(tmp_path, 2, scenario)
    assert b'"u0"' in bodies["127.0.0.2"] and b'"u1"' in bodies["127.0.0.3"]
    log = _log(tmp_path)
    assert [r["completion_tokens"] for r in log] == [2, 2]
    assert all(r["first_token"] is not None and r["chunks"] == 2 for r in log)


def test_proxy_releases_in_flight_when_client_leaves_mid_stream(tmp_path):
    async def scenario(base, hits, gates, urls, proxy):
        gates[0].clear()
        async with _client("127.0.0.2") as client:
            resp = await client.post(
                base + "/v1/chat/completions", json={"stream": True}, headers={"X-Stream": "1"}
            )
            await resp.content.readany()
            assert proxy.in_flight == 1 and proxy.upstream_in_flight == [1, 0]
            resp.close()
        gates[0].set()
        await _wait_for(lambda: proxy.in_flight == 0)
        return list(proxy.upstream_in_flight)

    assert _run_proxy_with_upstreams(tmp_path, 2, scenario) == [0, 0]
    [record] = _log(tmp_path)
    assert record["upstream_in_flight_at_start"] == 1 and "error" in record
