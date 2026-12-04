"""Arguments and bind addresses of the OpenEnv server used for training (standard library only).

`scripts/rl/serve_openenv.py` runs `openenv harbor serve` with these. What matters is who can reach what:
- the env server (task API, rollouts with any `llm_url`, the task browser that reads staged `tests/`)
  listens on loopback only: the trainer and the screener are on the host network, a sandbox is not;
- the capture proxy is the one thing a sandbox must reach: on the Docker bridge gateway, never on 0.0.0.0.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence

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


def pi_max_tokens(environ: Mapping[str, str]) -> int | None:
    """`PI_MAX_OUTPUT_TOKENS`: the per-turn output budget (`maxTokens`) Pi gets in a training or screening
    sandbox, or None to leave Pi's default (4096). A positive integer or an error."""
    raw = environ.get("PI_MAX_OUTPUT_TOKENS")
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise ValueError(f"PI_MAX_OUTPUT_TOKENS must be a positive integer, got {raw!r}")
    return value


def models_json_with_max_tokens(build: Callable[..., str], max_tokens: int) -> Callable[..., str]:
    """`build_models_json` of OpenEnv with `maxTokens` set on every model of the provider config."""

    def build_with(*args: object, **kwargs: object) -> str:
        document = json.loads(build(*args, **kwargs))
        for provider in document.get("providers", {}).values():
            for model in provider.get("models", []):
                model["maxTokens"] = max_tokens
        return json.dumps(document, indent=2)

    return build_with
