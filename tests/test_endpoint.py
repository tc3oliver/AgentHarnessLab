import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from conftest import eval_dict

from agent_harness_lab.benchmark.guard import verdict
from agent_harness_lab.core.config import EvalConfig
from agent_harness_lab.core.endpoint import EndpointInfo, ServedModel, probe_endpoint
from agent_harness_lab.core.manifest import Manifest, new_manifest

HARBOR = {"type": "harbor", "version": "0.27.0"}
seen: list[dict[str, str]] = []


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        seen.append({"path": self.path, **{k.lower(): v for k, v in self.headers.items()}})
        bodies = {
            "/v1/models": {
                "data": [
                    {"id": "other"},
                    {
                        "id": "m",
                        "max_model_len": 32768,
                        "owned_by": "vllm",
                        "root": "/w/m",
                        "permission": ["secret-ish"],
                    },
                ]
            },
            "/version": {"version": "0.11.0"},
        }
        if self.path not in bodies:
            self.send_response(401)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(bodies[self.path]).encode())

    def log_message(self, *args: Any) -> None: ...


@pytest.fixture
def server() -> Iterator[str]:
    seen.clear()
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def cfg(tasks: Path, tmp: Path, base_url: str, **over: Any) -> EvalConfig:
    return EvalConfig.model_validate(
        eval_dict(
            tasks,
            tmp,
            model={"id": "m", "revision_unpinned": True},
            inference={"backend": "openai_compatible", "base_url": base_url},
            runner=HARBOR,
            **over,
        )
    )


def test_probe_records_the_served_model_and_version_without_credentials(
    server: str, tasks: Path, tmp_path: Path
) -> None:
    info = probe_endpoint(cfg(tasks, tmp_path, server))
    assert info is not None and info.models == "ok" and info.version == "ok"
    assert info.served_model == ServedModel(id="m", max_model_len=32768, owned_by="vllm", root="/w/m")
    assert info.server_version == "0.11.0"
    assert {s["path"] for s in seen} == {"/v1/models", "/version"}
    assert not any(k in s for s in seen for k in ("authorization", "cookie", "x-api-key"))
    assert "permission" not in info.model_dump_json()


def test_unreachable_or_refused_endpoints_are_unavailable_not_invented(tasks: Path, tmp_path: Path) -> None:
    info = probe_endpoint(cfg(tasks, tmp_path, "http://127.0.0.1:9/v1"))
    assert info is not None and info.models.startswith("unavailable") and info.served_model is None
    assert info.server_version is None


def test_http_errors_and_unlisted_models_are_recorded_as_such(
    server: str, tasks: Path, tmp_path: Path
) -> None:
    info = probe_endpoint(cfg(tasks, tmp_path, server.replace("/v1", "/nope")))
    assert info is not None and info.models == "unavailable: HTTP 401"
    unlisted = EvalConfig.model_validate(
        eval_dict(
            tasks,
            tmp_path,
            model={"id": "zzz", "revision_unpinned": True},
            inference={"backend": "openai_compatible", "base_url": server},
            runner=HARBOR,
        )
    )
    got = probe_endpoint(unlisted)
    assert got is not None and got.models == "ok" and got.served_model is None


def test_tool_calling_is_what_the_harness_config_declares(server: str, tasks: Path, tmp_path: Path) -> None:
    config = cfg(
        tasks,
        tmp_path,
        server,
        harnesses=[
            {"name": "pi", "version": "1.0.0", "options": {"tool_calling": True}},
            {"name": "opencode", "version": "1.0.0"},
        ],
    )
    info = probe_endpoint(config)
    assert info is not None and info.tool_calling == {"pi": True, "opencode": None}


def test_no_base_url_means_no_probe(config: EvalConfig) -> None:
    assert probe_endpoint(config) is None


def manifest(config: EvalConfig, name: str, endpoint: EndpointInfo | None) -> Manifest:
    return new_manifest(config, [], 1, simulated=False, runtime={}, endpoint=endpoint).model_copy(
        update={"name": name}
    )


def facts(tasks: Path, tmp: Path, base: str, length: int | None, version: str | None) -> EndpointInfo:
    info = probe_endpoint(cfg(tasks, tmp, base))
    assert info is not None and info.served_model is not None
    return info.model_copy(
        update={
            "served_model": info.served_model.model_copy(update={"max_model_len": length}),
            "server_version": version,
        }
    )


def test_endpoint_differences_are_warnings_that_do_not_block(
    server: str, tasks: Path, tmp_path: Path
) -> None:
    config = cfg(tasks, tmp_path, server)
    a = manifest(config, "a", facts(tasks, tmp_path, server, 32768, "0.11.0"))
    b = manifest(config, "b", facts(tasks, tmp_path, server, 8192, "0.12.0"))
    v = verdict(a, b)
    assert v.comparable
    assert {(d.category, d.key, d.warning) for d in v.differences} == {
        ("endpoint", "max_model_len", True),
        ("endpoint", "server_version", True),
    }
    assert verdict(a, manifest(config, "c", facts(tasks, tmp_path, server, None, None))).differences == []
    assert verdict(a, manifest(config, "d", None)).differences == []


def test_old_manifests_without_an_endpoint_load(server: str, tasks: Path, tmp_path: Path) -> None:
    config = cfg(tasks, tmp_path, server)
    data = json.loads(manifest(config, "a", None).model_dump_json())
    del data["endpoint"]
    assert Manifest.model_validate(data).endpoint is None
