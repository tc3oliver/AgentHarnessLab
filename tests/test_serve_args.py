import subprocess
import sys

import pytest
from conftest import ROOT

from agent_harness_lab.training import serve_args
from agent_harness_lab.training.serve_args import build_args, listen_host

BRIDGE = "172.17.0.1"


def test_the_env_server_listens_on_loopback_and_nothing_on_every_interface() -> None:
    argv = build_args("/staged", ["--port", "8200", "--capture-port", "8300"], BRIDGE)
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv.count("--host") == 1 and serve_args.ANY not in argv
    assert argv[:2] == ["harbor", "serve"] and argv[argv.index("--dataset") + 1] == "/staged"
    assert (
        argv[argv.index("--expose") + 1] == "direct"
        and "--no-share-endpoint" in argv
        and "--no-visitor-endpoints" in argv
    )


def test_the_capture_proxy_moves_from_every_interface_to_the_bridge() -> None:
    assert listen_host(serve_args.ANY, BRIDGE) == BRIDGE
    assert listen_host("127.0.0.1", BRIDGE) == "127.0.0.1"
    assert listen_host(BRIDGE, BRIDGE) == BRIDGE


@pytest.mark.parametrize(
    "extra",
    [
        ["--host", serve_args.ANY],
        ["--host", "172.17.0.1"],
        ["--expose", "gradio"],
        ["--expose", "cloudflare"],
        ["--expose"],
        ["--expose=gradio"],
        ["--expose=direct"],
        ["--expose", "direct", "--expose", "gradio"],
        ["--host=0.0.0.0"],
        ["--hostname", "x"],
    ],
)
def test_a_caller_cannot_widen_the_listeners_or_open_a_tunnel(extra: list[str]) -> None:
    with pytest.raises(ValueError, match="refusing"):
        build_args("/staged", extra, BRIDGE)


def test_the_wrapper_adds_expose_direct_itself() -> None:
    argv = build_args("/staged", ["--port", "8200"], BRIDGE)
    assert argv.count("--expose") == 1 and "--port" in argv


def test_the_server_module_is_standard_library_only_and_works_under_isolated_mode() -> None:
    # serve_openenv.py runs `python -I` in a venv without this package and imports it from the source tree.
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from agent_harness_lab.training.serve_args import build_args;"
        "print(build_args('/s', [], '172.17.0.1')[:2])"
    )
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", code, str(ROOT / "src")], capture_output=True, text=True, check=True
    )
    assert "harbor" in out.stdout
    assert serve_args.ENV_HOST == "127.0.0.1"


def test_the_egress_probe_tells_an_answering_server_from_a_closed_one() -> None:
    import http.server
    import importlib.util
    import threading

    spec = importlib.util.spec_from_file_location("egress_probe", ROOT / "scripts/rl/egress_probe.py")
    assert spec and spec.loader
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    class Quiet(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: object) -> None:
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Quiet) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        assert probe.ask("127.0.0.1", port).startswith("ANSWERED b'HTTP/1.0 200")
        server.shutdown()
    assert probe.ask("127.0.0.1", port).startswith("connect failed")  # nothing listens any more
    assert probe.http("http://127.0.0.1:1/").startswith("FAILED")
