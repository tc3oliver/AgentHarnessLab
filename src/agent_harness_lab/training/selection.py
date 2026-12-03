"""Pre-registered task samples from a dataset config and its repository split.

Nothing here looks at a model's results except `band`, which picks training tasks from screening runs by a
rule fixed in advance (docs/plans/swe-grpo-run1.md). Samples are deterministic: tasks are ordered by
sha256("<seed>:<task id>"), so adding tasks to a dataset does not reshuffle the ones already chosen, and the
result is a JSON file with its own hash.

    python -m agent_harness_lab.training.selection pool  --dataset ... --split-file ... --part train ...
    python -m agent_harness_lab.training.selection eval  ... --out-dataset configs/datasets/X.yaml
    python -m agent_harness_lab.training.selection band  --pool pool.json --results results.jsonl ...
    python -m agent_harness_lab.training.selection stage --selection selection.json --out DIR ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from agent_harness_lab.core.config import (
    DatasetConfig,
    HarnessConfig,
    LocalSource,
    canonical_hash,
    load_dataset_config,
)
from agent_harness_lab.dataset.loaders import LocalDataset
from agent_harness_lab.dataset.splits import SplitFile
from agent_harness_lab.errors import ConfigError
from agent_harness_lab.evaluation import networks

Part = Literal["train", "validation"]


def _order(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def _norm(name: str) -> str:
    """Task directory names are lower-cased by neither source, and SWE-smith replaced '.' with '-'."""
    return name.lower().replace(".", "-")


def repository_of(task_id: str, repositories: Sequence[str]) -> str:
    """The repository a task id belongs to: ids start with `owner__name-`. The longest match wins."""
    found = [repo for repo in repositories if _norm(task_id).startswith(_norm(repo.replace("/", "__")) + "-")]
    if not found:
        raise ConfigError(f"task {task_id} matches none of the split's repositories")
    return max(found, key=len)


class Selection(BaseModel):
    """An immutable, hashed list of tasks and how it was chosen."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["eval", "pool", "band"]
    dataset: str
    dataset_tasks_hash: str
    split_file_hash: str
    part: Part
    seed: int
    rule: dict[str, Any]
    task_ids: list[str]
    repositories: dict[str, str]
    """Task id to repository."""
    hash: str

    @model_validator(mode="after")
    def _check(self) -> Selection:
        if set(self.repositories) != set(self.task_ids) or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task ids and repositories disagree, or an id is repeated")
        if self.hash != _digest(self.model_dump(mode="json", exclude={"hash"})):
            raise ValueError("selection hash does not match its content")
        return self

    def write(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> Selection:
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"invalid selection {path}: {exc}") from exc


def _digest(body: dict[str, Any]) -> str:
    return "sha256:" + canonical_hash(body)


def _selection(
    kind: Literal["eval", "pool", "band"],
    config: DatasetConfig,
    split: SplitFile,
    part: Part,
    seed: int,
    rule: dict[str, Any],
    repositories: Mapping[str, str],
) -> Selection:
    body: dict[str, Any] = {
        "kind": kind,
        "dataset": config.name,
        "dataset_tasks_hash": split.tasks_hash,
        "split_file_hash": split.hash,
        "part": part,
        "seed": seed,
        "rule": rule,
        "task_ids": list(repositories),
        "repositories": dict(repositories),
    }
    return Selection.model_validate({**body, "hash": _digest(body)})


def check_split(config: DatasetConfig, split: SplitFile) -> None:
    """The split must be of this dataset, as pinned in its config."""
    if split.dataset != config.name:
        raise ConfigError(f"split file is of '{split.dataset}', not '{config.name}'")
    if config.tasks_hash is None or split.tasks_hash != config.tasks_hash:
        raise ConfigError(
            f"split file was made for task list {split.tasks_hash}, the config pins {config.tasks_hash}"
        )


def choose(
    task_ids: Iterable[str],
    repositories: Sequence[str],
    *,
    seed: int,
    per_repo: int | None,
    max_repos: int | None = None,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Up to `per_repo` tasks of each repository (all if None), at most `max_repos` repositories.

    Repositories are taken in the order of sha256("<seed>:<repository>"), tasks in the order of
    sha256("<seed>:<task id>"). The result is ordered by repository, then by that task order.
    """
    by_repo: dict[str, list[str]] = defaultdict(list)
    for task_id in task_ids:
        if task_id not in exclude:
            by_repo[repository_of(task_id, repositories)].append(task_id)
    repos = sorted(by_repo, key=lambda r: _order(seed, r))[:max_repos]
    chosen: dict[str, str] = {}
    for repo in sorted(repos):
        for task_id in sorted(by_repo[repo], key=lambda t: _order(seed, t))[:per_repo]:
            chosen[task_id] = repo
    return chosen


def unrecorded_ids(config: DatasetConfig, task_ids: Iterable[str]) -> frozenset[str]:
    """Tasks whose ids pytest cannot select exactly and whose exact nodeids no oracle run has recorded.

    The verifier then matches those ids by prefix, so a parametrised case that goes missing is covered by its
    siblings: harmless for evaluation, exploitable under optimisation. `prepare.py` of the SWE datasets marks
    such a task with `"unrecorded_ids": true` in `tests/config.json`; other sources have no mark. A
    config.json that cannot be read or parsed counts as marked: the task is left out.
    """
    if not isinstance(config.source, LocalSource):
        return frozenset()
    root = Path(config.source.resolved_path())
    found = set()
    for task_id in task_ids:
        path = root / task_id / "tests" / "config.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue  # a dataset that does not carry the mark
        except (OSError, ValueError):
            found.add(task_id)  # unreadable: fail closed
            continue
        if not isinstance(data, dict) or data.get("unrecorded_ids") is True:
            found.add(task_id)
    return frozenset(found)


def blank_instruction(path: Path) -> bool:
    """Whether a task's `instruction.md` is missing, unreadable or only whitespace (fail closed)."""
    try:
        return not path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return True


def blank_instructions(config: DatasetConfig, task_ids: Iterable[str]) -> frozenset[str]:
    """Tasks whose instruction is blank: the agent would get no task, and OpenEnv looks tasks up by
    instruction text, so such tasks collide. 8,144 of the built SWE-smith-py tasks are like that
    (`prepare.py` now leaves them out, but the built directories still hold them). Only a local source is
    read; `stage` checks any source."""
    if not isinstance(config.source, LocalSource):
        return frozenset()
    root = Path(config.source.resolved_path())
    return frozenset(t for t in task_ids if blank_instruction(root / t / "instruction.md"))


def sample(
    kind: Literal["eval", "pool"],
    config: DatasetConfig,
    split: SplitFile,
    part: Part,
    *,
    seed: int,
    per_repo: int | None,
    max_repos: int | None = None,
    exclude: frozenset[str] = frozenset(),
    include_unrecorded: bool = False,
    include_blank: bool = False,
    exclude_repositories: Iterable[str] = (),
) -> Selection:
    check_split(config, split)
    half = split.train if part == "train" else split.validation
    left_out = sorted(exclude_repositories)
    unknown = [r for r in left_out if r not in {*split.train.repositories, *split.validation.repositories}]
    if unknown:
        raise ConfigError(
            f"excluded repositories that are in neither half of the split: {', '.join(unknown)}"
        )
    if left_out:
        exclude = exclude | {t for t in half.task_ids if repository_of(t, half.repositories) in left_out}
    skipped = frozenset() if kind == "eval" or include_unrecorded else unrecorded_ids(config, half.task_ids)
    blank = frozenset() if kind == "eval" or include_blank else blank_instructions(config, half.task_ids)
    exclude = exclude | skipped | blank
    chosen = choose(
        half.task_ids, half.repositories, seed=seed, per_repo=per_repo, max_repos=max_repos, exclude=exclude
    )
    if not chosen:
        raise ConfigError("the rule selects no task")
    rule: dict[str, Any] = {
        "per_repo": per_repo,
        "max_repos": max_repos,
        "excluded": len(exclude),
        "unrecorded_ids_skipped": len(skipped),
    }
    if blank:  # recorded only when used, so selections without blank tasks keep their hash
        rule["blank_instructions_skipped"] = len(blank)
    if left_out:  # recorded only when used, so selections without it keep their hash
        rule["excluded_repositories"] = left_out
    return _selection(kind, config, split, part, seed, rule, chosen)


def solve_rates(rows: Iterable[Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    """Task id to (solved, graded) from results.jsonl rows; infrastructure and verifier errors are skipped.

    A row whose verifier failed (`verifier_failed`) is not an attempt either: training scores it 0, a
    screening wants the task's real rate, and a resumed screening runs it again.

    A (task, attempt) may have several `infra_error` rows (a resumed screening runs it again) and one graded
    row; two graded rows for the same pair mean result files of different runs were mixed, which would count
    an attempt twice, so that is an error.
    """
    rates: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    seen: set[tuple[str, Any]] = set()
    for row in rows:
        if row["outcome"] in {"infra_error", "verifier_error"} or row.get("verifier_failed"):
            continue
        key = (row["task_id"], row.get("attempt"))
        if row.get("attempt") is not None and key in seen:
            raise ConfigError(
                f"two graded rows for task {key[0]} attempt {key[1]}: result files of different runs mixed"
            )
        seen.add(key)
        rates[row["task_id"]][1] += 1
        rates[row["task_id"]][0] += row["outcome"] == "solved"
    return {task_id: (s, g) for task_id, (s, g) in rates.items()}


def band(
    pool: Selection,
    config: DatasetConfig,
    split: SplitFile,
    rows: Iterable[Mapping[str, Any]],
    *,
    min_graded: int,
) -> Selection:
    """The pool's tasks that were solved sometimes but not always: 0 < solved < graded, graded >= min_graded.

    Only these give GRPO groups whose rollouts differ. The rule is fixed in the plan; it uses the screening
    results of training tasks only, never of validation tasks.
    """
    check_split(config, split)
    if pool.part != "train":
        raise ConfigError("a training band comes from the train part")
    if pool.split_file_hash != split.hash or pool.dataset_tasks_hash != split.tasks_hash:
        raise ConfigError("the pool was drawn from another split file or task list than the one given")
    rates = solve_rates(rows)
    kept = {
        t: pool.repositories[t]
        for t in pool.task_ids
        if t in rates and rates[t][1] >= min_graded and 0 < rates[t][0] < rates[t][1]
    }
    if not kept:
        raise ConfigError("no task is solved sometimes but not always")
    rule: dict[str, Any] = {
        "pool": pool.hash,
        "min_graded": min_graded,
        "pool_tasks": len(pool.task_ids),
        "screened": len(rates),
        "rates": {t: list(rates[t]) for t in kept},
    }
    return _selection("band", config, split, "train", pool.seed, rule, kept)


def dataset_for(config: DatasetConfig, selection: Selection) -> DatasetConfig:
    """The dataset config of a selection: the same source and split, only these tasks."""
    split_name: Part = selection.part
    short = "val" if split_name == "validation" else "train"
    return config.model_copy(
        update={
            "name": f"{config.name.removesuffix('-train')}-{short}-{selection.kind}",
            "split": split_name,
            "task_names": list(selection.task_ids),
            "tasks_hash": None,
            "n_tasks": None,
            "version": f"{config.version or ''}{selection.hash[:19]}".strip(),
        }
    )


def write_dataset_config(config: DatasetConfig, selection: Selection, out: Path) -> str:
    """Load the selected tasks, pin their hash and write the config. Return the pin."""
    chosen = dataset_for(config, selection)
    loaded = LocalDataset().load(chosen)
    from agent_harness_lab.dataset.loaders import tasks_hash

    pin = tasks_hash(loaded.tasks)
    wrong = [t.task_id for t in loaded.tasks if t.repository != selection.repositories[t.task_id].lower()]
    if wrong:
        raise ConfigError(f"tasks whose task.toml names another repository than their id: {wrong[:5]}")
    document = chosen.model_copy(
        update={
            "tasks_hash": pin,
            "notes": (
                f"{len(loaded.tasks)} tasks of {len({t.repository for t in loaded.tasks})} repositories, "
                f"chosen by agentlab.training.selection ({selection.kind}, seed {selection.seed}, "
                f"rule {selection.rule}); "
                f"selection hash {selection.hash}, split file hash {selection.split_file_hash}. "
                f"Part of {config.name}; the directory is not in git."
            ),
        }
    ).model_dump(mode="json", exclude_none=True)
    out.write_text(yaml.safe_dump(document, sort_keys=False, width=110), encoding="utf-8")
    return pin


def stage(
    sources: Sequence[tuple[DatasetConfig, Selection]],
    out: Path,
    *,
    hosts: Sequence[str],
    harness: HarnessConfig | None = None,
    allow_validation: bool = False,
) -> list[str]:
    """Copy the selected tasks into `out/NNNN__<id>`, in order, ready for `openenv harbor serve`.

    Only train selections, unless `allow_validation`: a staged directory is what the trainer is served. The
    selection must be of the dataset config's task list. `solution/` is not copied: a rollout does not need it
    and the served directory is readable by the env server.

    Several (dataset, selection) pairs go into one directory, one after the other, so a run can train on both
    sources. Each copy gets `[environment] network_mode = "allowlist"` with `hosts` as the only allowed host,
    so the sandbox reaches the capture proxy and nothing else, the verifier included. With `harness`, the task
    also runs from its prebuilt image. A task with its own network policy or a compose file is refused.
    """
    from agent_harness_lab.evaluation import images

    for config, selection in sources:
        if selection.part != "train" and not allow_validation:
            raise ConfigError(
                f"selection {selection.hash[:19]} is of the {selection.part} part: add --allow-validation"
            )
        if selection.dataset != config.name or config.tasks_hash != selection.dataset_tasks_hash:
            raise ConfigError(
                f"selection {selection.hash[:19]} is not of dataset '{config.name}' as its config pins it"
            )
    loaded_sources = [LocalDataset().load(dataset_for(config, selection)) for config, selection in sources]
    blank = [
        t.task_id
        for loaded in loaded_sources
        for t in loaded.tasks
        if blank_instruction(t.path / "instruction.md")
    ]
    if blank:
        raise ConfigError(
            f"{len(blank)} selected tasks have a blank instruction.md and are not staged "
            f"(OpenEnv looks tasks up by instruction text): {', '.join(blank[:5])}"
        )
    out.mkdir(parents=True, exist_ok=False)
    names: list[str] = []
    for (_, selection), loaded in zip(sources, loaded_sources, strict=True):
        by_id = {t.task_id: t for t in loaded.tasks}
        for task_id in selection.task_ids:
            task = by_id[task_id]
            image = images.prebuilt_image(task, harness) if harness is not None else None
            name = f"{len(names):04d}__{task_id}"
            images.stage_task(
                task,
                out / name,
                image=image,
                inference_only=True,
                allowed_hosts=list(hosts),
                verifier_subnet=True,
            )
            shutil.rmtree(out / name / "solution", ignore_errors=True)
            names.append(name)
    if len(set(names)) != len(names) or len({n.split("__", 1)[1] for n in names}) != len(names):
        raise ConfigError("a task id is in two of the selections")
    index = {"selections": [s.hash for _, s in sources], "tasks": names, "hosts": list(hosts)}
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return names


def _read_rows(path: Path) -> list[dict[str, Any]]:
    from agent_harness_lab.training.grpo import read_rows

    try:
        return read_rows(path)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, required=True, help="dataset config of the full source")
    parser.add_argument("--split-file", type=Path, required=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_harness_lab.training.selection", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("eval", "pool"):
        p = sub.add_parser(name)
        _common(p)
        p.add_argument(
            "--part", choices=["train", "validation"], default="validation" if name == "eval" else "train"
        )
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--per-repo", type=int, default=0, help="0 takes every task of each repository")
        p.add_argument("--max-repos", type=int, default=0, help="0 takes every repository")
        p.add_argument("--exclude", type=Path, help="selection files whose tasks are left out")
        p.add_argument(
            "--exclude-repos",
            type=Path,
            help="JSON {KEY: {owner/name: ...}} of repositories left out (swe-train/vendored_copies.json)",
        )
        p.add_argument("--exclude-repos-key", help="KEY of --exclude-repos (swegym or swesmith-py)")
        if name == "pool":
            p.add_argument(
                "--include-unrecorded",
                action="store_true",
                help="also draw tasks whose inexact test ids have no recorded nodeids (default: skip them)",
            )
            p.add_argument(
                "--include-blank",
                action="store_true",
                help="also draw tasks whose instruction.md is blank (default: skip them); reproduces a "
                "pool drawn before that guard, such as the SWE-smith pool f99992fc",
            )
        p.add_argument("--out", type=Path, required=True, help="selection file")
        if name == "eval":
            p.add_argument(
                "--out-dataset", type=Path, help="write a dataset config of the selection (loads it)"
            )
    b = sub.add_parser("band")
    _common(b)
    b.add_argument("--pool", type=Path, required=True)
    b.add_argument(
        "--results", type=Path, required=True, nargs="+", help="results.jsonl of the screening runs"
    )
    b.add_argument("--min-graded", type=int, default=3)
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("stage")
    s.add_argument(
        "--dataset", type=Path, required=True, action="append", help="once per --selection, in order"
    )
    s.add_argument("--selection", type=Path, required=True, action="append")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument(
        "--host",
        action="append",
        help="the one host the sandbox may reach (default: the inference forwarder)",
    )
    s.add_argument(
        "--allow-validation", action="store_true", help="stage a validation selection (eval staging)"
    )
    s.add_argument("--harness", type=Path, help="harness config: stage with its prebuilt images")
    args = parser.parse_args(argv)
    try:
        config = load_dataset_config(args.dataset[0] if args.command == "stage" else args.dataset)
        if args.command in ("eval", "pool"):
            split = SplitFile.read(args.split_file)
            exclude = frozenset(
                t for f in ((args.exclude and [args.exclude]) or []) for t in Selection.read(f).task_ids
            )
            if bool(args.exclude_repos) != bool(args.exclude_repos_key):
                raise ConfigError("--exclude-repos and --exclude-repos-key go together")
            repos_out: Iterable[str] = ()
            if args.exclude_repos:
                listing = json.loads(args.exclude_repos.read_text(encoding="utf-8"))
                if args.exclude_repos_key not in listing:
                    raise ConfigError(f"{args.exclude_repos} has no key '{args.exclude_repos_key}'")
                repos_out = listing[args.exclude_repos_key]
            selection = sample(
                args.command,
                config,
                split,
                args.part,
                seed=args.seed,
                per_repo=args.per_repo or None,
                max_repos=args.max_repos or None,
                exclude=exclude,
                include_unrecorded=getattr(args, "include_unrecorded", False),
                include_blank=getattr(args, "include_blank", False),
                exclude_repositories=repos_out,
            )
            selection.write(args.out)
            repos = len(set(selection.repositories.values()))
            print(
                f"{args.command}: {len(selection.task_ids)} tasks of {repos} repositories, {selection.hash}"
            )
            if args.command == "eval" and args.out_dataset:
                pin = write_dataset_config(config, selection, args.out_dataset)
                print(f"dataset config {args.out_dataset}: tasks_hash {pin}")
        elif args.command == "band":
            split = SplitFile.read(args.split_file)
            rows = [r for path in args.results for r in _read_rows(path)]
            kept = band(Selection.read(args.pool), config, split, rows, min_graded=args.min_graded)
            kept.write(args.out)
            pool_ids = set(Selection.read(args.pool).task_ids)
            failed = sum(1 for r in rows if r["task_id"] in pool_ids and r.get("verifier_failed"))
            print(f"band: {len(kept.task_ids)} of {kept.rule['pool_tasks']} tasks, selection {kept.hash}")
            print(f"verifier_failed rows of this pool (not counted as attempts): {failed}")
        else:
            harness = None
            if args.harness:
                from agent_harness_lab.core.config import read_yaml

                harness = HarnessConfig.model_validate(read_yaml(args.harness))
            if len(args.dataset) != len(args.selection):
                raise ConfigError("give one --dataset for each --selection")
            pairs = [
                (load_dataset_config(d), Selection.read(f))
                for d, f in zip(args.dataset, args.selection, strict=True)
            ]
            names = stage(
                pairs,
                args.out,
                hosts=args.host or [networks.PROXY_HOST],
                harness=harness,
                allow_validation=args.allow_validation,
            )
            print(f"staged {len(names)} tasks in {args.out}")
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
