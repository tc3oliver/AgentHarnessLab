"""Runs in the OpenEnv server (`pi_compaction.AGENT_CLASS`), not in the trainer or CI: it imports OpenEnv."""

from typing import Any

from openenv.harbor.install_fixes import InterceptPi

from agent_harness_lab.training.pi_compaction import settings_command


class NoCompactionPi(InterceptPi):  # type: ignore[misc]
    """`InterceptPi`, plus Pi's settings with automatic compaction off when the seam asks (training)."""

    async def setup(self, environment: Any) -> None:
        await super().setup(environment)
        command = settings_command(self._intercept_config)
        if command:
            await self.exec_as_agent(environment, command=command)
