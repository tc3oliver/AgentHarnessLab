"""Pi in the OpenEnv training seam without automatic compaction. Standard library only.

Pi (1.5.2) summarises its history when the context nears the window (`compaction.enabled`, default true, in
`~/.pi/agent/settings.json`; `_checkCompaction` returns at once when it is false, for the threshold and for
the overflow-recovery case). The summary call is a model call that the capture does not count but Pi's
trajectory (ATIF) does, so the capture check refuses the rollout as `turn_mismatch`, and the later turns would
be trained under a prompt the earlier ones never saw. With compaction off, a conversation that outgrows the
engine's context is expected to end at the proxy's context budget (`context_limit`) and be graded, as
OpenCode's does (`opencode_v2.COMPACTION_OFF`); that is not yet verified on a real engine.

The switch is part of the seam's `training_kwargs`, which OpenEnv applies only to a rollout with a training
sampling (`purpose=train`); evaluation (`purpose=eval`) behaves as before: the agent class is ours for both,
but without the flag its `setup` does exactly what OpenEnv's `InterceptPi.setup` does.
`scripts/rl/serve_openenv.py` registers it (`install`) and refuses to start when it cannot; the sandbox side
is `training.pi_agent`.
"""

from __future__ import annotations

import dataclasses
import json
import shlex
from collections.abc import Callable, Mapping
from typing import Any

AGENT_CLASS = "agent_harness_lab.training.pi_agent:NoCompactionPi"
SETTINGS_PATH = "~/.pi/agent/settings.json"
SETTINGS = {"compaction": {"enabled": False}}
"""Pi's settings key (docs/settings.md of the package, "Compaction")."""

CONFIG_KEY = "compaction"
CONFIG_OFF = "off"
TRAINING_KWARGS: dict[str, Any] = {"intercept_config": {CONFIG_KEY: CONFIG_OFF}}
"""Merged into the seam's `intercept_config` by `Seam.resolve(training=True)`; absent for evaluation."""


def settings_command(intercept_config: Mapping[str, Any]) -> str | None:
    """The shell command that writes Pi's settings in the sandbox, or None when compaction stays as it is."""
    if intercept_config.get(CONFIG_KEY) != CONFIG_OFF:
        return None
    return f"mkdir -p ~/.pi/agent && printf '%s' {shlex.quote(json.dumps(SETTINGS))} > {SETTINGS_PATH}"


def make_seam(pi_seam: Any) -> Any:
    """OpenEnv's `pi` seam with our agent class and the training switch; everything else is kept."""
    merged = {**pi_seam.training_kwargs}
    for key, value in TRAINING_KWARGS.items():
        merged[key] = {**merged.get(key, {}), **value}
    return dataclasses.replace(pi_seam, import_path=AGENT_CLASS, training_kwargs=merged)


def install(registry: dict[str, Any], log: Callable[[str], None]) -> bool:
    """Replace the `pi` entry of the registry; False (and a log line) when it is not the seam we know."""
    seam = registry.get("pi")
    if seam is None or seam.import_path != "openenv.harbor.install_fixes:InterceptPi":
        log("pi: the seam is not OpenEnv's InterceptPi seam, compaction is left on")
        return False
    registry["pi"] = make_seam(seam)
    log("pi: automatic compaction is off for training rollouts (purpose=train); evaluation is unchanged")
    return True
