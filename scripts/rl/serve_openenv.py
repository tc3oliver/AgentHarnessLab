"""`openenv harbor serve` for training: env server on loopback, capture proxy on the bridge, Harbor 0.27.0.

Run from a venv with `openenv[harbor]==0.14.0` and `harbor==0.27.0` (OpenEnv resolves 0.25.0, which has no network
policy; 0.27.0 works with it, checked with `build_trial_config` and `Trial.create`, see docs/RL_GUIDE.md).

Three things on top of `rollout_bridge.py` of the pilot (OpenEnv itself stays unmodified):
- The env server (:8200) listens on 127.0.0.1 only; the capture proxy (:8300) is the only listener on the bridge.
- Every rollout's trial gets the evaluation runner's network: a /28 of $TRIAL_SUBNETS for its default network and a one-port
  forwarder (`ahl-inference-fwd`) to the capture proxy, which is the only host the staged task allows. See
  `agent_harness_lab.training.openenv_net`.
- `openenv.harbor.rollout.build_trial_config` is wrapped so that the installed Pi in the prebuilt task image is
  used (`skip_install`): under the allowlist nothing can be installed, and the image's version is the pinned one.
- A task graded in a separate verifier container gets two /28s and its own copy of the staged task (see
  `openenv_net.prepare_trial`); `override_error_policy` is the runner's; a verifier that started and failed scores 0
  with `verifier_failed` (`zero_failed_verifier`).
- Tasks staged by `training.selection stage` carry `[environment] network_mode = "allowlist"` with the forwarder as the only
  allowed host, so the capture proxy's port is reachable and nothing else, verifier included.

Usage: python -I serve_openenv.py STAGED_TASKS_DIR [openenv harbor serve options]
"""

import logging
import os
import sys
from pathlib import Path

import uvicorn

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src")
)  # the package is not in this venv; -I drops PYTHONPATH
from agent_harness_lab.training.serve_args import (
    build_args,
    listen_host,
    models_json_with_max_tokens,
    pi_max_tokens,
)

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
from openenv.harbor import seams
from harbor.models.verifier.result import VerifierResult
from harbor.trial.trial import Trial

from agent_harness_lab.evaluation import networks
from agent_harness_lab.training.openenv_net import NOT_VERIFIED, TrialNetworks, zero_failed_verifier
from agent_harness_lab.training.opencode_v2 import describe as describe_seam
from agent_harness_lab.training.opencode_v2 import register as register_opencode_v2
from agent_harness_lab.training.opencode_v2 import fatal_means_not_ok, reject_multi_root
from agent_harness_lab.training.pi_compaction import install as install_pi_compaction
from agent_harness_lab.training import model_not_served

# Next to the staged tasks, so that a rollout's copy of a task is made of hard links (same file system).
STAGED = Path(sys.argv[1]).resolve()
DEFAULT_OVERLAYS = STAGED.with_name(STAGED.name + ".trials")
_build = rollout.build_trial_config
_run_trial = rollout._run_trial
_nets: TrialNetworks | None = None


def trial_networks() -> TrialNetworks:
    """Built on first use: the pool looks at the host's networks, and the server has not started before that."""
    global _nets
    if _nets is None:
        scan = networks.cached(networks.taken)  # one scan per 15 s, not one per rollout on the event loop
        pool = networks.SubnetPool(
            networks.parse_pool(os.environ.get("TRIAL_SUBNETS", "10.231.0.0/16")), scan(), scan=scan
        )
        _nets = TrialNetworks(pool, Path(os.environ.get("OVERLAY_DIR", str(DEFAULT_OVERLAYS))))
    return _nets


def build_trial_config(**kwargs):
    """Each rollout gets its own subnet and a forwarder to the capture proxy; the agent uses the forwarder's name."""

    def make(url, overlay, task_dir):
        config = _build(**{**kwargs, "intercept_url": url, "task_dir": task_dir})
        config.agent.kwargs = {**config.agent.kwargs, "skip_install": True}
        config.environment.extra_docker_compose = [overlay]
        # As the evaluation runner: Harbor 0.27.0 skips the verifier after errors it may only have guessed.
        config.override_error_policy = {n: {"should_grade": True} for n in NOT_VERIFIED}
        return config

    return trial_networks().build(
        kwargs["trial_name"], kwargs["intercept_url"], Path(kwargs["task_dir"]), make
    )


_create = Trial.create.__func__


async def create_trial(cls, config):
    """A trial that fails to be created is never run, so `run_trial` never releases its subnet."""
    return await trial_networks().create(config.trial_name, lambda: _create(cls, config))


async def run_trial(trial, on_trial_created):
    try:
        result = await _run_trial(trial, on_trial_created)
        if zero_failed_verifier(result, VerifierResult):
            logging.getLogger("serve_openenv").warning(
                "verifier failed, scored 0: %s", trial.config.trial_name
            )
        return result
    finally:
        trial_networks().release(trial.config.trial_name)


# OpenEnv 0.14.0 has a seam for OpenCode v1 only; v2 (the version the reference release and our evaluations use) is added here, on request
# (ENABLE_OPENCODE_V2=1), replacing any seam of that name, and the seam that serves each harness is logged at startup.
_log = logging.getLogger("serve_openenv")
register_opencode_v2(seams.SEAMS, seams.Seam, seams.OPENCODE_PROVIDER, os.environ, _log.warning)
# Pi's automatic compaction adds a model call that the capture does not see: such a rollout fails the capture check. Off for training rollouts only.
if not install_pi_compaction(seams.SEAMS, _log.error):
    sys.exit(
        "pi: automatic compaction could not be switched off for training rollouts (see the line above); not starting"
    )
for _name in ("pi", "opencode", "opencode-v2"):
    if _name in seams.SEAMS:
        _log.warning("%s", describe_seam(_name, seams.get(_name)))
# Pi's per-turn output budget in the sandbox: OpenEnv's models.json sets none, so Pi uses its default of 4096. PI_MAX_OUTPUT_TOKENS=8192 sets
# it (S3c, plan Amendment 11); unset leaves the models.json as OpenEnv writes it.
_pi_max_tokens = pi_max_tokens(os.environ)
if _pi_max_tokens is not None:
    from openenv.harbor import install_fixes

    install_fixes.build_models_json = models_json_with_max_tokens(
        install_fixes.build_models_json, _pi_max_tokens
    )
    _log.warning("pi: maxTokens %d in the sandbox's models.json (PI_MAX_OUTPUT_TOKENS)", _pi_max_tokens)
_run_rollout = rollout.run_rollout
not_served = model_not_served.install()  # on the capture proxy's logger


async def run_rollout(*args, **kwargs):
    """OpenEnv's rollout, then the OpenCode capture check: a train rollout whose agent turns come from several roots is marked unusable (`opencode_v2.reject_multi_root`)."""
    result = await _run_rollout(*args, **kwargs)
    not_served.annotate(
        result
    )  # the engine's 404 "model does not exist" goes into the findings (the ledger reads it)
    reject_multi_root(result, kwargs.get("harness", ""))
    if fatal_means_not_ok(result):
        _log.warning("a rollout with a fatal finding was ok: marked not ok (%s)", result.error)
    return result


rollout.run_rollout = run_rollout
rollout.build_trial_config = build_trial_config
Trial.create = classmethod(create_trial)
rollout._run_trial = run_trial

if __name__ == "__main__":
    try:
        argv = build_args(sys.argv[1], sys.argv[2:], BRIDGE)
    except ValueError as exc:
        sys.exit(str(exc))
    sys.argv = ["openenv", *argv]
    from openenv.cli.__main__ import main

    main()
