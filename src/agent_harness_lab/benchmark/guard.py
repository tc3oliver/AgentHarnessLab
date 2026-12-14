"""Say exactly why two runs are or are not comparable. Built on `Manifest.comparability()`; no inference.

A run is *controlled* when it was made with the same harness and configuration as the run it is compared
with, and *native* when each model ran with its own recommended settings. The label is declared at run time
(`benchmark run --mode`) and stored in the manifest. Controlled and native results are never mixed. For two
native runs the sampling and serving settings may differ (that is the point of native); everything else must
still match.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from agent_harness_lab.core.manifest import Manifest

Category = Literal[
    "simulated",
    "mode",
    "suite",
    "profile",
    "benchmarks",
    "tasks_hash",
    "dataset",
    "harness",
    "config",
    "endpoint",
    "images",
]

_NATIVE_FREE = {"sampling", "server_args"}
_BENCHMARK_KEYS: dict[str, Category] = {
    "suite": "suite",
    "suite_version": "suite",
    "profile": "profile",
    "benchmarks": "benchmarks",
}


class Difference(BaseModel):
    category: Category
    key: str
    base: str
    candidate: str
    expected: bool = False
    """True for a difference that native mode allows; it is shown but does not block."""
    warning: bool = False
    """True for a difference that is listed but never blocks (what the endpoint reported)."""

    def line(self) -> str:
        note = " (expected for native runs)" if self.expected else " (warning)" if self.warning else ""
        return f"{self.category}: {self.key}: base {self.base} / candidate {self.candidate}{note}"


class Verdict(BaseModel):
    base_mode: str
    candidate_mode: str
    differences: list[Difference]

    @property
    def blocking(self) -> list[Difference]:
        return [d for d in self.differences if not d.expected and not d.warning]

    @property
    def comparable(self) -> bool:
        return not self.blocking

    @property
    def mode(self) -> str:
        return self.base_mode if self.base_mode == self.candidate_mode else "mixed"


def _mode(manifest: Manifest) -> str:
    return manifest.benchmark.mode if manifest.benchmark and manifest.benchmark.mode else "unlabelled"


def _show(value: Any) -> str:
    text = str(value)
    return text if len(text) <= 300 else text[:297] + "..."


def _changed(a: Any, b: Any) -> tuple[Any, Any]:
    """Only what differs: the differing keys of a mapping, the entries of a list that are on one side only,
    and for lists of named mappings the differing keys of each name."""
    if isinstance(a, dict) and isinstance(b, dict):
        keys = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]
        reduced = {k: _changed(a.get(k), b.get(k)) for k in sorted(keys, key=str)}
        return {k: x for k, (x, _) in reduced.items()}, {k: y for k, (_, y) in reduced.items()}
    if isinstance(a, list) and isinstance(b, list):
        if all(isinstance(i, dict) and "name" in i for i in (*a, *b)):
            return _changed({i["name"]: i for i in a}, {i["name"]: i for i in b})
        return [i for i in a if i not in b], [i for i in b if i not in a]
    return a, b


def _diff(category: Category, key: str, a: Any, b: Any, *, expected: bool = False) -> Difference:
    a, b = _changed(a, b)
    return Difference(category=category, key=key, base=_show(a), candidate=_show(b), expected=expected)


def verdict(base: Manifest, candidate: Manifest) -> Verdict:
    a, b = base.comparability(), candidate.comparability()
    modes = (_mode(base), _mode(candidate))
    native = modes == ("native", "native")
    found: list[Difference] = []
    if modes[0] != modes[1]:
        found.append(_diff("mode", "mode", *modes))
    for key in a:
        if a[key] == b[key]:
            continue
        if key == "simulated":
            found.append(_diff("simulated", key, a[key], b[key]))
        elif key == "benchmark":
            x, y = a[key] or {}, b[key] or {}
            if not x or not y:
                found.append(
                    _diff("suite", "benchmark", "none" if not x else "set", "none" if not y else "set")
                )
                continue
            found += [
                _diff(_BENCHMARK_KEYS[k], k, x[k], y[k]) for k in _BENCHMARK_KEYS if x.get(k) != y.get(k)
            ]
        elif key == "datasets":
            found += _datasets(a[key], b[key])
        elif key in ("harnesses", "observed_harness_versions"):
            found.append(_diff("harness", key, a[key], b[key]))
        else:
            found.append(_diff("config", key, a[key], b[key], expected=native and key in _NATIVE_FREE))
    found += _endpoint(base, candidate) + _images(base, candidate)
    return Verdict(base_mode=modes[0], candidate_mode=modes[1], differences=found)


def _endpoint(base: Manifest, candidate: Manifest) -> list[Difference]:
    """Context length and server version when both runs observed them; unknown on a side is no difference."""
    a, b = base.endpoint, candidate.endpoint
    if a is None or b is None:
        return []
    pairs = {
        "max_model_len": (
            a.served_model and a.served_model.max_model_len,
            b.served_model and b.served_model.max_model_len,
        ),
        "server_version": (a.server_version, b.server_version),
    }
    return [
        Difference(category="endpoint", key=k, base=str(x), candidate=str(y), warning=True)
        for k, (x, y) in pairs.items()
        if x is not None and y is not None and x != y
    ]


def _datasets(a: list[tuple[str, ...]], b: list[tuple[str, ...]]) -> list[Difference]:
    by_a, by_b = {x[0]: x for x in a}, {x[0]: x for x in b}
    found = []
    for name in sorted(by_a.keys() | by_b.keys()):
        x, y = by_a.get(name), by_b.get(name)
        if x == y:
            continue
        if x is None or y is None:
            found.append(_diff("dataset", name, "present" if x else "absent", "present" if y else "absent"))
        elif x[-1] != y[-1]:
            found.append(_diff("tasks_hash", name, x[-1], y[-1]))
        else:
            found.append(_diff("dataset", name, x[1:4], y[1:4]))
    return found


def explain(v: Verdict) -> str:
    return "\n".join(f"  - {d.line()}" for d in v.differences)


def _images(base: Manifest, candidate: Manifest) -> list[Difference]:
    """Base images of the same task with another digest, or pinned on one side only: a warning."""
    a = base.benchmark.base_images if base.benchmark else {}
    b = candidate.benchmark.base_images if candidate.benchmark else {}
    found = [
        Difference(
            category="images", key=t, base=a[t].split("@")[-1], candidate=b[t].split("@")[-1], warning=True
        )
        for t in sorted(a.keys() & b.keys())
        if a[t] != b[t]
    ]
    if a.keys() ^ b.keys():
        found.append(
            Difference(
                category="images",
                key="pinned tasks",
                base=str(len(a)),
                candidate=str(len(b)),
                warning=True,
            )
        )
    return found
