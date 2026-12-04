"""One GRPO run over several harnesses (Pi and OpenCode): rows, routing, shares, per-harness limits.

Standard library only, like `grpo.py`: the trainer container imports it from the read-only source mount.

Design (docs/RL_GUIDE.md, "Joint runs"): TRL forwards only the prompt and a group counter to the session
factory, and the counter restarts on resume, so the harness travels in the prompt. A dataset row is a
(task, harness) pair whose user message starts with `[harness:NAME]`; the routing factory strips the tag
before the instruction lookup and hands the rollout to that harness's own factory (one OpenEnv server and
staged directory per harness). A TRL group is one row repeated, so a group has one harness and its
advantage is standardised within it. Nothing here runs unless `JOINT_HARNESSES` is set: a Pi-only run
keeps its path.
"""

from __future__ import annotations

import logging
import random
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_harness_lab.training.grpo import Run1, StopWindow

TAG = re.compile(r"\A\[harness:([A-Za-z0-9][A-Za-z0-9._-]*)\]\n")


def tag_text(harness: str, text: str) -> str:
    return f"[harness:{harness}]\n{text}"


def split_tag(text: str) -> tuple[str | None, str]:
    """(harness, text without the tag); (None, text) when there is no tag."""
    match = TAG.match(text)
    return (match.group(1), text[match.end() :]) if match else (None, text)


def tag_prompt(prompt: Any, harness: str) -> Any:
    """The prompt (a message list or a string) with the tag at the start of its last message."""
    if isinstance(prompt, list) and prompt and isinstance(prompt[-1], dict):
        last = {**prompt[-1], "content": tag_text(harness, str(prompt[-1].get("content") or ""))}
        return [*prompt[:-1], last]
    return tag_text(harness, str(prompt or ""))


def strip_prompt(prompt: Any) -> tuple[str | None, Any]:
    """(harness, prompt without the tag), for the shapes `harbor_env.harness._instruction_of` reads."""
    if isinstance(prompt, list) and prompt and isinstance(prompt[-1], dict):
        harness, text = split_tag(str(prompt[-1].get("content") or ""))
        return harness, [*prompt[:-1], {**prompt[-1], "content": text}]
    if isinstance(prompt, dict):
        key = "instruction" if "instruction" in prompt else "content"
        harness, text = split_tag(str(prompt.get(key) or ""))
        return harness, {**prompt, key: text}
    harness, text = split_tag(str(prompt or ""))
    return harness, text


@dataclass(frozen=True)
class HarnessSpec:
    """One harness of a joint run: where it rolls out, its limits, its share and its stop window."""

    name: str
    url: str
    split: str
    agent_timeout_sec: float
    agent_step_limit: int
    share: float = 1.0
    window: StopWindow = field(default_factory=StopWindow)


def parse_map(raw: str | None, cast: Callable[[str], Any], what: str) -> dict[str, Any]:
    """`name=value,name=value` (commas or spaces), e.g. `opencode-v2=1800`."""
    out: dict[str, Any] = {}
    for item in (raw or "").replace(",", " ").split():
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise ValueError(f"{what}: {item!r} is not name=value")
        try:
            out[name] = cast(value)
        except ValueError:
            raise ValueError(f"{what}: bad value in {item!r}") from None
    return out


def joint_specs(
    environ: Mapping[str, str], run: Run1, primary_url: str, primary_split: str, primary: str = "pi"
) -> list[HarnessSpec] | None:
    """The harnesses of a joint run, or None for the Pi-only path (`JOINT_HARNESSES` unset or empty).

    `JOINT_HARNESSES`: the extra harnesses, `name=url|split` separated by spaces; the primary one (Pi) is the
    script's own server and staged directory. Per-harness overrides, each `name=value` list, default to
    `Run1` and may name only configured harnesses: `HARNESS_AGENT_TIMEOUT_SEC`, `HARNESS_AGENT_STEP_LIMIT`,
    `HARNESS_SHARES` (share of groups; default 1 each), `HARNESS_STOP_WINDOW` (rollouts),
    `HARNESS_NO_VERDICT_LIMIT` and `HARNESS_VERIFIER_FAILED_LIMIT` (fractions).
    """
    extra = (environ.get("JOINT_HARNESSES") or "").split()
    if not extra:
        return None
    where: dict[str, tuple[str, str]] = {primary: (primary_url, primary_split)}
    for item in extra:
        name, sep, target = item.partition("=")
        url, bar, split = target.partition("|")
        if not (sep and bar and name and url and split):
            raise ValueError(f"JOINT_HARNESSES: {item!r} is not name=url|split")
        if name in where:
            raise ValueError(f"JOINT_HARNESSES: harness {name!r} is configured twice")
        if not TAG.match(f"[harness:{name}]\n"):
            raise ValueError(f"JOINT_HARNESSES: {name!r} is not a harness name")
        where[name] = (url, split)
    maps = {
        key: parse_map(environ.get(var), cast, var)
        for key, var, cast in (
            ("timeout", "HARNESS_AGENT_TIMEOUT_SEC", float),
            ("steps", "HARNESS_AGENT_STEP_LIMIT", int),
            ("share", "HARNESS_SHARES", float),
            ("window", "HARNESS_STOP_WINDOW", int),
            ("no_verdict", "HARNESS_NO_VERDICT_LIMIT", float),
            ("failed", "HARNESS_VERIFIER_FAILED_LIMIT", float),
        )
    }
    for key, values in maps.items():
        unknown = sorted(set(values) - set(where))
        if unknown:
            raise ValueError(
                f"per-harness setting {key}: unknown harness {unknown} (configured: {sorted(where)})"
            )
        if any(v <= 0 for v in values.values()):
            raise ValueError(f"per-harness setting {key}: values must be positive")
    base = StopWindow()
    return [
        HarnessSpec(
            name,
            url,
            split,
            maps["timeout"].get(name, run.agent_timeout_sec),
            maps["steps"].get(name, run.agent_step_limit),
            maps["share"].get(name, 1.0),
            StopWindow(
                maps["window"].get(name, base.window),
                maps["no_verdict"].get(name, base.limit),
                maps["failed"].get(name, base.failed_limit),
            ),
        )
        for name, (url, split) in where.items()
    ]


def interleave(
    rows: Mapping[str, Sequence[dict[str, Any]]], shares: Mapping[str, float], seed: int = 0
) -> list[dict[str, Any]]:
    """The dataset of a joint run: tagged rows in a fixed order whose share of groups per harness is `shares`.

    Each harness keeps `share * scale` of its rows (a seeded subset, original order), `scale` the largest that
    fits every harness's rows. Equal shares therefore keep every row of both only when the harnesses have the
    same number of rows; with unequal counts (39 vs 20) every harness keeps as many rows as the smallest one
    (20 of each) and the rest are dropped, with a warning; `kept_tasks` says which. The order is a smooth
    weighted round-robin over the kept counts, so a prefix of any length is close to the ratio in dispatch
    order (TRL reads the dataset in order without shuffling; rollouts then finish in any order).
    Deterministic: a resumed run rebuilds the same dataset, and TRL resumes by row index.
    """
    names = sorted(rows)
    scale = min(len(rows[n]) / shares[n] for n in names)
    kept = {}
    for n in names:
        count = min(len(rows[n]), max(1, int(shares[n] * scale + 1e-9)))
        picked = sorted(random.Random(f"{seed}:{n}").sample(range(len(rows[n])), count))  # noqa: S311
        kept[n] = [
            {**rows[n][i], "harness": n, "prompt": tag_prompt(rows[n][i]["prompt"], n)} for i in picked
        ]
    for n in names:
        if len(kept[n]) < len(rows[n]):
            logging.getLogger(__name__).warning(
                "%s: %d of %d rows kept to hold the shares %s", n, len(kept[n]), len(rows[n]), dict(shares)
            )
    total = sum(len(v) for v in kept.values())
    credit = dict.fromkeys(names, 0.0)
    taken = dict.fromkeys(names, 0)
    out: list[dict[str, Any]] = []
    for _ in range(total):
        for n in names:
            credit[n] += len(kept[n]) / total
        n = max((m for m in names if taken[m] < len(kept[m])), key=lambda m: (credit[m], -names.index(m)))
        credit[n] -= 1.0
        out.append(kept[n][taken[n]])
        taken[n] += 1
    return out


def routing_factory(specs: Sequence[HarnessSpec], factory_cls: Any, **common: Any) -> RoutingFactory:
    """A `RoutingFactory` with one `factory_cls` (OpenEnv's `HarborSessionFactory`) per harness: its server,
    staged directory, agent timeout and step limit, the rest (`common`) shared. A `functools.partial` of this
    pickles into TRL's rollout worker."""
    return RoutingFactory(
        {
            s.name: factory_cls(
                s.url,
                split=s.split,
                harness=s.name,
                agent_timeout_sec=s.agent_timeout_sec,
                agent_step_limit=s.agent_step_limit,
                **common,
            )
            for s in specs
        }
    )


class RoutingFactory:
    """`harness_session_factory` for several harnesses: strips the tag and creates the session on that
    harness's own factory. Picklable (TRL builds it again in its rollout worker) when its factories are."""

    def __init__(self, factories: Mapping[str, Any], fallback: str | None = None) -> None:
        self.factories = dict(factories)
        self.fallback = fallback  # for an untagged prompt; None refuses it

    def harness_for(self, task: Any) -> str:
        harness, _ = strip_prompt(task)
        harness = harness or self.fallback
        if harness not in self.factories:
            raise KeyError(
                f"prompt has no known harness tag (got {harness!r}; configured {sorted(self.factories)})"
            )
        return harness

    def create(self, task: Any, seed: int | None = None, episode_id: str | None = None) -> Any:
        harness = self.harness_for(task)
        return self.factories[harness].create(strip_prompt(task)[1], seed=seed, episode_id=episode_id)

    def prompt_rows(self) -> dict[str, list[dict[str, Any]]]:
        return {name: f.prompt_rows() for name, f in self.factories.items()}

    @property
    def model(self) -> Any:
        return next(iter(self.factories.values())).model

    @model.setter
    def model(self, value: Any) -> None:
        for f in self.factories.values():
            f.model = value  # TRL sets `model` per rollout

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in {"factories", "fallback"}:
            raise AttributeError(name)
        return getattr(next(iter(self.factories.values())), name)


def kept_tasks(dataset: Iterable[Mapping[str, Any]]) -> dict[str, list[int]]:
    """The `task_index` of each harness's rows in a joint dataset (plan.json: which tasks were kept)."""
    out: dict[str, list[int]] = {}
    for row in dataset:
        out.setdefault(str(row["harness"]), []).append(int(row["task_index"]))
    return {n: sorted(v) for n, v in out.items()}


DURATION_RULE = (
    "per harness: median agent wall_s (rollouts.jsonl) of the last duration_window * num_generations "
    "rollouts above duration_stop_frac * that harness's agent_timeout_sec; "
    "TRL's rollout/duration_s is not used"
)
"""The duration stop of every run since Amendment 10, per harness here; recorded in plan.json."""


def harness_report(
    rows: Iterable[Mapping[str, Any]], since: float, until: float
) -> dict[str, dict[str, int]]:
    """Per harness, the samples (rollouts logged) and trainable tokens in `rollouts.jsonl` rows with
    `since < time <= until`; `tokens` counts only rows that carry it,
    `no_model_calls` those with 0 tokens. Rows without a harness are skipped."""
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        name, at = row.get("harness"), row.get("time")
        if not name or not isinstance(at, (int, float)) or not since < at <= until:
            continue
        entry = out.setdefault(str(name), {"samples": 0, "tokens": 0, "no_model_calls": 0})
        entry["samples"] += 1
        if isinstance(row.get("tokens"), int):
            entry["tokens"] += row["tokens"]
            entry["no_model_calls"] += row["tokens"] == 0
    return out


def screen_options(
    argv: Sequence[str], environ: Mapping[str, str], run: Run1
) -> tuple[list[str], str | None, float, int]:
    """`screen_swe.py`'s command line: the positional arguments, the `--harness NAME` given (None: the Pi
    default, whose rows keep their shape), and the agent timeout and step limit for that harness. The limits
    are `Run1`'s unless `HARNESS_AGENT_TIMEOUT_SEC` / `HARNESS_AGENT_STEP_LIMIT` (`name=value` lists, as for a
    joint run) name the harness."""
    args = list(argv)
    harness = None
    if "--harness" in args:
        at = args.index("--harness")
        if at + 1 >= len(args) or args[at + 1].startswith("-"):
            raise ValueError("--harness needs a name")
        harness = args[at + 1]
        del args[at : at + 2]
        if not TAG.match(f"[harness:{harness}]\n"):
            raise ValueError(f"{harness!r} is not a harness name")
    if harness is None:  # the Pi default reads no HARNESS_*: a leftover variable cannot change it
        return args, None, run.agent_timeout_sec, run.agent_step_limit
    timeouts = parse_map(environ.get("HARNESS_AGENT_TIMEOUT_SEC"), float, "HARNESS_AGENT_TIMEOUT_SEC")
    steps = parse_map(environ.get("HARNESS_AGENT_STEP_LIMIT"), int, "HARNESS_AGENT_STEP_LIMIT")
    for what, values in (("HARNESS_AGENT_TIMEOUT_SEC", timeouts), ("HARNESS_AGENT_STEP_LIMIT", steps)):
        if any(v <= 0 for v in values.values()):
            raise ValueError(f"{what}: values must be positive")
    return (
        args,
        harness,
        timeouts.get(harness, run.agent_timeout_sec),
        steps.get(harness, run.agent_step_limit),
    )


def screen_purpose(argv: Sequence[str]) -> tuple[list[str], str]:
    """`--purpose eval|train` of `screen_swe.py` and the arguments without it. `eval` (the default) is a plain
    evaluation rollout; `train` runs it as the trainer's: the harness's training seam settings (OpenCode v2:
    session title and compaction off, the deny policy), the training sampling and capture, and a rollout
    whose capture is refused is not ok. A screen that looks for the training band uses `train`."""
    args = list(argv)
    if "--purpose" not in args:
        return args, "eval"
    at = args.index("--purpose")
    if at + 1 >= len(args) or args[at + 1] not in ("eval", "train"):
        raise ValueError("--purpose needs eval or train")
    purpose = args[at + 1]
    del args[at : at + 2]
    return args, purpose
