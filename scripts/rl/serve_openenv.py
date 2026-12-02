"""`openenv harbor serve` for training: env server on loopback, capture proxy on the bridge, Harbor 0.27.0.

Run from a venv with `openenv[harbor]==0.14.0` and `harbor==0.27.0` (OpenEnv resolves 0.25.0, which has no network
policy; 0.27.0 works with it, checked with `build_trial_config` and `Trial.create`, see docs/RL_GUIDE.md).

Two things on top of `rollout_bridge.py` of the pilot (OpenEnv itself stays unmodified):
- The env server (:8200) listens on 127.0.0.1 only; the capture proxy (:8300) is the only listener on the bridge.
- `openenv.harbor.rollout.build_trial_config` is wrapped so that the installed Pi in the prebuilt task image is
  used (`skip_install`): under the allowlist nothing can be installed, and the image's version is the pinned one.
- Tasks staged by `training.selection stage` carry `[environment] network_mode = "allowlist"` with the bridge
  address as the only allowed host, so the capture proxy is reachable and nothing else, verifier included.

Usage: python -I serve_openenv.py STAGED_TASKS_DIR [openenv harbor serve options]
"""

import os
import sys
from pathlib import Path

import uvicorn

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src")
)  # the package is not in this venv; -I drops PYTHONPATH
from agent_harness_lab.training.serve_args import build_args, listen_host

from openenv.core.harness.capture import forwarding
from openenv.core.harness.capture import runner as capture_runner

BRIDGE = os.environ.get("BRIDGE", "172.17.0.1")
_Config = uvicorn.Config


class BridgeConfig(_Config):
    def __init__(self, app, host="127.0.0.1", *args, **kwargs):
        super().__init__(app, listen_host(host, BRIDGE), *args, **kwargs)


uvicorn.Config = BridgeConfig


def _health_instance(port: int) -> str | None:
    import httpx

    try:
        resp = httpx.get(f"http://{BRIDGE}:{port}/health", timeout=2.0)
        return str(resp.json().get("instance") or "unknown") if resp.status_code == 200 else None
    except Exception:
        return None


capture_runner._health_instance = _health_instance
_init = forwarding.DirectExposure.__init__
forwarding.DirectExposure.__init__ = lambda self, advertise_host=BRIDGE, scheme="http": _init(
    self, advertise_host, scheme
)

import openenv.harbor.rollout as rollout

_build = rollout.build_trial_config


def build_trial_config(**kwargs):
    config = _build(**kwargs)
    config.agent.kwargs = {**config.agent.kwargs, "skip_install": True}
    return config


rollout.build_trial_config = build_trial_config

if __name__ == "__main__":
    try:
        argv = build_args(sys.argv[1], sys.argv[2:], BRIDGE)
    except ValueError as exc:
        sys.exit(str(exc))
    sys.argv = ["openenv", *argv]
    from openenv.cli.__main__ import main

    main()
