"""Arguments and bind addresses of the OpenEnv server used for training (standard library only).

`scripts/rl/serve_openenv.py` runs `openenv harbor serve` with these. What matters is who can reach what:
- the env server (task API, rollouts with any `llm_url`, the task browser that reads staged `tests/`)
  listens on loopback only: the trainer and the screener are on the host network, a sandbox is not;
- the capture proxy is the one thing a sandbox must reach: on the Docker bridge gateway, never on 0.0.0.0.
"""

from __future__ import annotations

from collections.abc import Sequence

ENV_HOST = "127.0.0.1"
ANY = "0.0.0.0"  # noqa: S104 - the address OpenEnv asks for, which listen_host replaces


def listen_host(requested: str, bridge: str) -> str:
    """Where a listener OpenEnv wanted on every interface goes instead: the bridge gateway."""
    return bridge if requested == ANY else requested


def build_args(staged: str, extra: Sequence[str], bridge: str) -> list[str]:
    """The `openenv` command line (after the program name) for a staged task directory.

    Refuses any argument that starts with `--expose` (`gradio` and `cloudflare` open public tunnels, and
    `--expose=gradio` or a repeated `--expose` must not slip past a check of the next word) or `--host` (set
    here). `--expose direct` is added below. Everything else is passed on.
    """
    args = list(extra)
    for arg in args:
        if arg.startswith(("--expose", "--host")):
            raise ValueError(
                f"refusing {arg}: --expose is always direct and --host is set by this wrapper (loopback)"
            )
    return [
        "harbor",
        "serve",
        "--dataset",
        staged,
        "--expose",
        "direct",
        *args,
        "--host",
        ENV_HOST,
        "--no-share-endpoint",
        "--no-visitor-endpoints",
        "--no-add-datasets",
        "--no-rollouts",
    ]
