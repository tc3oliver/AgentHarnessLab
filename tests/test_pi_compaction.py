"""Pi's automatic compaction: off in the training seam (purpose=train), unchanged for evaluation."""

import asyncio
import importlib
import json
import subprocess
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from agent_harness_lab.training import pi_compaction as pc

OPENENV_PI = "openenv.harbor.install_fixes:InterceptPi"


@dataclass(frozen=True)
class FakeSeam:
    name: str = "pi"
    import_path: str | None = OPENENV_PI
    training_kwargs: dict[str, Any] = field(default_factory=dict)
    status: str = "validated"


def test_no_command_unless_the_seam_asked_for_it() -> None:
    assert pc.settings_command({}) is None  # evaluation: the seam adds nothing
    assert pc.settings_command({"base_url": "http://x", "api_key": "k", "model": "m"}) is None
    assert pc.settings_command({"compaction": "on"}) is None


def test_the_command_writes_pi_settings_with_compaction_disabled(tmp_path: Path) -> None:
    command = pc.settings_command(pc.TRAINING_KWARGS["intercept_config"])
    assert command is not None
    subprocess.run(  # noqa: S603
        ["/bin/sh", "-c", command], check=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    )
    assert json.loads((tmp_path / ".pi" / "agent" / "settings.json").read_text()) == {
        "compaction": {"enabled": False}
    }


def test_the_seam_switches_compaction_off_for_training_only() -> None:
    seam = pc.make_seam(FakeSeam(training_kwargs={"intercept_config": {"other": "kept"}}))
    assert seam.import_path == pc.AGENT_CLASS
    assert seam.training_kwargs == {"intercept_config": {"other": "kept", "compaction": "off"}}
    assert seam.name == "pi" and seam.status == "validated"  # nothing else changes
    assert FakeSeam().training_kwargs == {}  # the original is not mutated


def test_install_replaces_only_openenvs_pi_seam() -> None:
    registry: dict[str, Any] = {"pi": FakeSeam(), "opencode": FakeSeam(name="opencode", import_path=None)}
    lines: list[str] = []
    assert pc.install(registry, lines.append) is True
    assert registry["pi"].import_path == pc.AGENT_CLASS and registry["opencode"].import_path is None
    assert "off for training" in lines[0]
    other: dict[str, Any] = {"pi": FakeSeam(import_path="somewhere:Else")}
    assert pc.install(other, lines.append) is False and other["pi"].import_path == "somewhere:Else"
    assert pc.install({}, lines.append) is False
    assert "left on" in lines[-1]


def test_with_openenv_installed_training_resolves_the_switch_and_evaluation_does_not() -> None:
    seams = pytest.importorskip("openenv.harbor.seams")
    original = seams.SEAMS["pi"]
    registry = dict(seams.SEAMS)
    assert pc.install(registry, lambda _line: None)
    seam = registry["pi"]
    args = {"base_url": "http://p:8300", "session": "s", "model": "m"}
    _, train, _, _ = seam.resolve(**args, training=True)
    _, evaluation, _, _ = seam.resolve(**args)
    _, before, _, _ = original.resolve(**args)
    assert train["intercept_config"]["compaction"] == "off"
    assert evaluation == before and "compaction" not in evaluation["intercept_config"]


class _Recorder:
    def __init__(self, intercept_config: dict[str, str]) -> None:
        self._intercept_config = intercept_config
        self.commands: list[str] = []

    async def setup(self, environment: Any) -> None:
        self.commands.append("models.json")

    async def exec_as_agent(self, environment: Any, command: str) -> None:
        self.commands.append(command)


@pytest.fixture
def agent_class(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    install_fixes = types.ModuleType("openenv.harbor.install_fixes")
    install_fixes.InterceptPi = _Recorder  # type: ignore[attr-defined]
    for name in ("openenv", "openenv.harbor"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "openenv.harbor.install_fixes", install_fixes)
    monkeypatch.delitem(sys.modules, "agent_harness_lab.training.pi_agent", raising=False)
    yield importlib.import_module("agent_harness_lab.training.pi_agent").NoCompactionPi
    sys.modules.pop(
        "agent_harness_lab.training.pi_agent", None
    )  # the fake InterceptPi must not leak into later tests


def test_the_agent_writes_the_settings_after_models_json_only_when_asked(agent_class: Any) -> None:
    train = agent_class(pc.TRAINING_KWARGS["intercept_config"])
    asyncio.run(train.setup(object()))
    assert train.commands[0] == "models.json" and len(train.commands) == 2
    assert "settings.json" in train.commands[1] and '"enabled": false' in train.commands[1]
    evaluation = agent_class({"base_url": "http://x"})
    asyncio.run(evaluation.setup(object()))
    # Same behaviour as InterceptPi for evaluation: the class differs, `setup` adds nothing (no settings file)
    assert evaluation.commands == ["models.json"]
