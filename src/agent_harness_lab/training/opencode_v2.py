"""OpenCode v2 (`@opencode/cli` 2.2.7) in the OpenEnv rollout path. Standard library only.

OpenEnv 0.14.0 has a seam for OpenCode v1 only. This module builds the v2 one (the provider block that
points the agent at the capture proxy, and the training tool policy) and the capture check that goes with
it; `scripts/rl/serve_openenv.py` does the OpenEnv wiring (docs/RL_GUIDE.md, "OpenCode v2 rollouts").

Capture check. OpenEnv already demotes the calls that the agent's own trajectory does not count (session
titles) to `auxiliary` conversations and does not train them. It does not refuse a rollout whose *agent*
turns come from several conversation roots, which is what a compaction (the history replaced by a
summary) or a subagent produces. Such a trace cannot be packed as one thread, and its later turns would
be credited with the task's reward under a prompt the earlier turns never saw. `reject_multi_root` marks
that rollout unusable the way OpenEnv marks a broken capture (a `[FATAL` finding and `ok=False`), so the
trainer drops it as unscorable instead of training on it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Protocol

logger = logging.getLogger(__name__)

DENIED_TOOLS = ("task", "question", "webfetch", "websearch")
"""No delegation (nested sessions are missing from the harness trajectory, so they cannot be attributed),
no interactive questions (nobody answers), no web (the sandbox has no network). OpenEnv's v1 seam turns
off the first three through `tools`; v2 takes the same decision as hard-deny policies, the mechanism
Harbor 0.27.0 uses for `disable_web_search`."""

MULTI_ROOT_FINDING = "[FATAL multi_root_agent_capture]"
CHECKED_HARNESSES = frozenset({"opencode", "opencode-v2"})
"""Pi keeps its path unchanged: only these harness names get the root check."""


def deny_policies() -> list[dict[str, str]]:
    return [{"action": "tool.use", "resource": f"{tool}:*", "effect": "deny"} for tool in DENIED_TOOLS]


AGENT_ENV = {"OPENCODE_DISABLE_FILEWATCHER": "1", "OPENCODE_FILEWATCHER_DISABLE": "1"}
"""OpenCode's file watcher uses inotify, and the limit on inotify instances (`fs.inotify.max_user_instances`,
128) is per host user: the root of every container counts against one budget. On a busy host other containers
use it up, and 2.2.7 does not fail when `inotify_init` is refused: its server child starts and says nothing,
the agent makes no model call and runs into its timeout. Measured: with every free instance held elsewhere,
`opencode run --standalone` never got past "cli starting"; with either variable set it started normally. Both
names are in the 2.2.7 binary; setting both costs nothing."""

COMPACTION_OFF = {"auto": False, "prune": False}
"""OpenCode compacts a long conversation by replacing its history with a summary, which makes a second
conversation root that cannot be trained as one thread. 2.2.7's config has `compaction.auto` and
`compaction.prune` (read from the binary's config parser); both off, a conversation that outgrows the
engine's context fails there instead of being rewritten."""


TITLE_OFF = {"title": {"disable": True}}
"""Without it OpenCode asks the model for a session title before the first agent turn: a second, tool-less
conversation root (OpenEnv keeps it out of the training turns) that costs one model call of the rollout's
budget. `agent.title.disable` in 2.2.7's config removes the request (checked against a scripted endpoint: the
first request is then the agent's)."""


def training_config() -> dict[str, Any]:
    return {
        "opencode_config": {
            "policies": deny_policies(),
            "compaction": dict(COMPACTION_OFF),
            "agent": {k: dict(v) for k, v in TITLE_OFF.items()},
        }
    }


def provider_block(provider: str, base_url: str, session: str, model: str) -> dict[str, Any]:
    """OpenCode's provider block for the capture proxy.

    Harbor's V2 agent converts a v1-style `provider` entry to its native `providers` form.
    """
    return {
        "opencode_config": {
            "provider": {
                provider: {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Harbor Intercept",
                    "options": {"baseURL": f"{base_url}/v1", "apiKey": session, "timeout": 600_000},
                    "models": {model: {"name": model}},
                }
            }
        }
    }


def make_seam(seam_cls: Callable[..., Any], provider: str) -> Any:
    """The `opencode-v2` seam.

    `seam_cls` is OpenEnv's `Seam` and `provider` its `OPENCODE_PROVIDER`. The provider is not named
    `openai`, so Harbor does not forward the grader's API key into the sandbox.
    """
    return seam_cls(
        name="opencode-v2",
        dialect="openai_chat",
        model_fmt=provider + "/{model}",
        env={},
        agent_env=dict(AGENT_ENV),
        kwargs=lambda base_url, session, model: provider_block(provider, base_url, session, model),
        training_kwargs=training_config(),
        status="untested",
        notes="Added by scripts/rl/serve_openenv.py: OpenEnv 0.14.0 has no seam for OpenCode v2.",
    )


ENABLE_VARIABLE = "ENABLE_OPENCODE_V2"


def register(
    registry: dict[str, Any],
    seam_cls: Callable[..., Any],
    provider: str,
    environ: Mapping[str, str],
    log: Callable[[str], None],
) -> bool:
    """Put the `opencode-v2` seam into OpenEnv's registry only when `ENABLE_OPENCODE_V2=1`.

    An existing entry of that name (a future OpenEnv release may ship one) is replaced, never kept: ours
    carries the training deny policy, and the replacement is logged.
    """
    if environ.get(ENABLE_VARIABLE) != "1":
        log(f"opencode-v2 seam not registered ({ENABLE_VARIABLE} is not 1)")
        return False
    if "opencode-v2" in registry:
        shipped = describe("opencode-v2", registry["opencode-v2"])
        log(f"opencode-v2: replacing the seam OpenEnv ships ({shipped})")
    registry["opencode-v2"] = make_seam(seam_cls, provider)
    return True


def describe(harness: str, seam: Any) -> str:
    """One line saying which seam serves a harness: name, status, import path, where its config comes from."""
    source = (
        getattr(seam.kwargs, "__module__", "?") + "." + getattr(seam.kwargs, "__qualname__", "?")
        if seam.kwargs
        else "-"
    )
    policies = bool(getattr(seam, "training_kwargs", {}).get("opencode_config", {}).get("policies"))
    return (
        f"harness {harness} -> seam {seam.name} status={seam.status} import_path={seam.import_path} "
        f"kwargs_from={source} training_deny_policies={policies}"
    )


class Result(Protocol):
    rollout_type: str
    ok: bool
    error: str | None
    findings: list[str]
    conversations: list[Any]


def agent_roots(result: Result) -> list[Any]:
    return [c for c in result.conversations if c.role == "agent"]


def fatal_means_not_ok(result: Result) -> bool:
    """A `[FATAL` finding makes the rollout unusable: its exit code must not be 0.

    OpenEnv does this for the findings it raises itself. Exit code 0 with a fatal finding would reach TRL as
    a rollout that claims to be usable; its capture check then raises and stops the whole rollout worker. So
    this is applied to every rollout the server returns. Returns True if it had to change something.
    """
    if result.ok and any(str(f).startswith("[FATAL") for f in result.findings):
        result.ok = False
        result.error = result.error or next(str(f) for f in result.findings if str(f).startswith("[FATAL"))
        return True
    return False


def reject_multi_root(result: Result, harness: str) -> str | None:
    """Mark a train rollout of an OpenCode harness unusable if its agent turns come from several roots.

    Returns the reason if it did. Auxiliary roots (session titles) and discarded retries are fine:
    OpenEnv already keeps them out of the training turns.
    """
    if harness not in CHECKED_HARNESSES or result.rollout_type != "train" or not result.ok:
        return None
    roots = agent_roots(result)
    if len(roots) <= 1:
        return None
    other = len(result.conversations) - len(roots)
    turns = ", ".join(str(c.n_turns) for c in roots)
    reason = (
        f"{len(roots)} agent conversation roots ({turns} turns; {other} auxiliary or discarded): "
        "a compaction or a subagent started a new conversation, so the turns cannot be one training thread"
    )
    result.findings.append(f"{MULTI_ROOT_FINDING} {reason}")
    result.ok = False
    result.error = result.error or reason
    logger.warning("rejected a %s rollout: %s", harness, reason)
    return reason
