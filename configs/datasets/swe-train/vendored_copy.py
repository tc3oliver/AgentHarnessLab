# ruff: noqa
"""Vendored-copy check of a repository, run inside a task image of that repository. Standard library only.

In SWE-smith-py the gold "fix" is the upstream code, so any other copy of the repository's package in the image
gives it away: a package vendored by another one (`pip/_vendor/pyparsing`), a wheel in `ensurepip/_bundled`, a
standard library twin (`tomli` and `tomllib`), a copy in a tarball. The check finds every such copy of each
top-level package of /testbed, whatever its version, and the fixed lines of the mounted task wherever they
appear outside /testbed (the check of leak_check.py).

    docker run --rm --network none -v TASK:/task:ro -v vendored_copy.py:/vendored_copy.py:ro \
        -v leak_check.py:/leak_check.py:ro IMAGE bash -c 'source /opt/miniconda3/bin/activate; conda activate testbed; python /vendored_copy.py'

One copy is not a leak: an installed copy of the repository itself, directly in a `site-packages` or
`dist-packages` directory, that no longer holds a fixed file. Dockerfiles built by prepare.py delete the installed
copies of the files a task's fix changes; this check does not trust that and looks for the fixed files in the copy. Everything else is a copy to remove or a
repository to leave out. Prints one JSON object; exit 1 if the repository is flagged. The pure functions are tested
in tests/test_swe_train.py.
"""

import hashlib
import json
import os
import sys

REPO = os.path.realpath(
    os.environ.get("SWE_TRAIN_REPO", "/testbed")
)  # as leak_check.py: another directory in SWE-rebench images
SKIP_DIRS = ("/proc", "/sys", "/dev", "/task", "/tests", "/solution", "/logs", "/leak", "/testbed")
NOT_PACKAGES = frozenset(
    "tests test testing docs doc examples example benchmarks benchmark scripts script tools build dist setup conftest "
    "noxfile tasks fabfile site-packages venv env node_modules".split()
)
# Packages the standard library carries a (nearly) identical twin of: package name -> path inside the stdlib.
STDLIB_TWINS = {
    "tomli": "tomllib",
    "importlib_metadata": "importlib/metadata",
    "importlib_resources": "importlib/resources",
}
ARCHIVES = (".whl", ".zip", ".egg")
TARBALLS = (".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz")
MAX_FILES = 500
VENDOR_MARKS = ("_vendor", "vendor", "_vendored", "extern", "_extern", "third_party", "thirdparty")


def python_files(path, name):
    """`name/sub/x.py` for each Python file of the package directory (at most MAX_FILES, sorted)."""
    found = []
    for base, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for file in sorted(files):
            if file.endswith(".py"):
                found.append(
                    name + "/" + os.path.relpath(os.path.join(base, file), path).replace(os.sep, "/")
                )
    return sorted(found)[:MAX_FILES]


def top_packages(repo=REPO, hints=()):
    """Top-level packages and modules of the repository: name -> its Python files relative to the package's parent.

    Directories with an __init__.py in the repository root or in src/, and single modules in the root; test, docs and
    build directories are not packages. `hints` are paths of files a fix changes: their top directory counts too.
    """
    found = {}
    for base in (repo, os.path.join(repo, "src")):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if name.startswith((".", "_test", "__")) or name in NOT_PACKAGES:
                continue
            if os.path.isdir(path) and os.path.exists(os.path.join(path, "__init__.py")):
                found[name] = python_files(path, name)
            elif base == repo and name.endswith(".py") and name[:-3] not in NOT_PACKAGES:
                found[name[:-3]] = [name]
    for hint in hints:
        parts = hint.replace("\\", "/").split("/")
        if parts[0] == "src":
            parts = parts[1:]
        if len(parts) > 1 and parts[0] not in found and parts[0] not in NOT_PACKAGES:
            for base in (repo, os.path.join(repo, "src")):
                path = os.path.join(base, parts[0])
                if os.path.isdir(path):
                    found[parts[0]] = python_files(path, parts[0])
                    break
    return found


def own_install(path):
    """An installed copy of the repository itself: the directory sits directly in a site-packages or dist-packages."""
    return os.path.basename(os.path.dirname(path.rstrip("/"))) in ("site-packages", "dist-packages")


def copy_kind(path, package):
    """'installed' (not a leak: prepare.py deletes the copies of the files a task fixes), 'vendored', 'stdlib' or 'other'."""
    if own_install(path):
        return "installed"
    parts = path.split("/")
    if any(part in VENDOR_MARKS for part in parts[:-1]):
        return "vendored"
    twin = STDLIB_TWINS.get(package)
    if (
        twin
        and path.rstrip("/").endswith("/" + twin)
        and "site-packages" not in parts
        and "dist-packages" not in parts
    ):
        return "stdlib"
    return "other"


def rel_keys(path_in_archive):
    """Every suffix of a member path: 'a/b/pyparsing/core.py' -> 'a/b/pyparsing/core.py', 'b/pyparsing/core.py', ..."""
    parts = path_in_archive.split("/")
    return ["/".join(parts[i:]) for i in range(len(parts))]


def archive_matches(names, rels):
    """Members of an archive that are a file of the package (same path below the package directory)."""
    wanted = set(rels)
    return [name for name in names if name.endswith(".py") and any(key in wanted for key in rel_keys(name))]


def enough_files(matched, total):
    """A same-named directory is a copy when it holds at least two files of the package and a quarter of them (a
    one-file package: that file). One shared name such as `__init__.py` or `release.py` does not make a copy."""
    if total <= 1:
        return matched >= 1
    return matched >= 2 and matched * 4 >= total


def is_copy(copy):
    """Whether a candidate found by scan() is a copy of the package. Not an installed copy of the repository itself;
    a module of the same name must share half its lines; a directory named like the package inside a `_vendor`
    directory is a copy if it shares one file other than __init__.py; elsewhere the rule of enough_files."""
    if copy["kind"] == "installed":  # trusted only if the fixed files are really gone from it
        return bool(copy.get("fixed_present"))
    if copy.get("similarity") is not None:
        return copy["similarity"] >= 0.5
    if copy["kind"] == "vendored" and copy["shared"] >= 1:
        return True
    return enough_files(copy["matched"], copy["of"])


def line_overlap(copy, original):
    """Share of the original's lines (stripped, 4+ characters) that the copy has."""
    try:
        with open(original, errors="replace") as handle:
            wanted = {line.strip() for line in handle if len(line.strip()) >= 4}
        with open(copy, errors="replace") as handle:
            have = {line.strip() for line in handle}
    except OSError:
        return 0.0
    return len(wanted & have) / len(wanted) if wanted else 0.0


def module_overlap(archive, member, original):
    """line_overlap() of a member of a zip archive (a wheel, an egg) against the repository's file."""
    try:
        import zipfile

        with zipfile.ZipFile(archive) as handle:
            text = handle.read(member).decode("utf-8", "replace")
        with open(original, errors="replace") as source:
            wanted = {line.strip() for line in source if len(line.strip()) >= 4}
    except Exception:
        return 0.0
    have = {line.strip() for line in text.splitlines()}
    return len(wanted & have) / len(wanted) if wanted else 0.0


def file_digest(path):
    try:
        with open(path, "rb") as handle:
            return hashlib.sha1(handle.read(5000000)).hexdigest()
    except OSError:
        return None


def present(path):
    """The Python file, or only its bytecode (`__pycache__/x.*.pyc`, `x.pyc`), is there."""
    if os.path.isfile(path):
        return True
    folder, name = os.path.split(path)
    stem = name[:-3] if name.endswith(".py") else name
    if os.path.isfile(os.path.join(folder, stem + ".pyc")):
        return True
    try:
        return any(
            f.startswith(stem + ".") and f.endswith(".pyc")
            for f in os.listdir(os.path.join(folder, "__pycache__"))
        )
    except OSError:
        return False


def compare_dir(copy, name, rels, repo=REPO):
    """(matched, same, shared): files of the package that the copy directory also has (as source or as bytecode
    only), the identical sources among them, and those that are not __init__.py."""
    matched = same = shared = 0
    for rel in rels:
        inside = rel[len(name) + 1 :] if rel != name else ""
        path = os.path.join(copy, inside) if inside else copy
        if inside == "" and not path.endswith(".py"):
            continue
        if present(path):
            matched += 1
            shared += os.path.basename(path) != "__init__.py"
            same += file_digest(path) == file_digest(os.path.join(repo, rel))
    return matched, same, shared


def fixed_present(copy, package, fixed):
    """The fixed files (paths in the repository) that an installed copy still holds, as source or bytecode."""
    found = []
    for rel in fixed:
        rel = rel[4:] if rel.startswith("src/") else rel
        if (
            os.path.isdir(copy)
            and rel.startswith(package + "/")
            and present(os.path.join(copy, rel[len(package) + 1 :]))
        ):
            found.append(rel)
        elif os.path.isfile(copy) and rel == package + ".py":
            found.append(rel)
    return found


def scan(repo=REPO, hints=(), root="/"):
    """Every copy of a top-level package of `repo` outside it, found below `root`. `hints`: the fixed files."""
    packages = top_packages(repo, hints)
    names = {}
    for package in packages:
        names.setdefault(package, []).append(package)
        twin = STDLIB_TWINS.get(package)
        if twin:
            names.setdefault(twin.split("/")[-1], []).append(package)
    dirs, archives, tarballs = {}, [], []
    for base, subdirs, files in os.walk(root):
        subdirs[:] = [
            d for d in subdirs if os.path.join(base, d) not in SKIP_DIRS and os.path.join(base, d) != repo
        ]
        for d in subdirs:
            if d in names:
                dirs.setdefault(d, []).append(os.path.join(base, d))
        for file in files:
            if file.endswith(ARCHIVES):
                archives.append(os.path.join(base, file))
            elif file.endswith(TARBALLS):
                tarballs.append(os.path.join(base, file))
            elif file.endswith(".py") and file[:-3] in names and base != repo:
                dirs.setdefault(file[:-3], []).append(os.path.join(base, file))
    copies = []
    for found, owners in names.items():
        for package in owners:
            twin = STDLIB_TWINS.get(package)
            for path in sorted(dirs.get(found, [])):
                if found != package and not (twin and path.endswith("/" + twin)):
                    continue
                similarity = None
                if os.path.isdir(path):
                    matched, same, shared = compare_dir(path, package, packages[package], repo)
                elif packages[package] == [
                    package + ".py"
                ]:  # a module is copied by a module of the same name
                    original = os.path.join(repo, package + ".py")
                    matched, same, shared = 1, int(file_digest(path) == file_digest(original)), 1
                    similarity = round(line_overlap(path, original), 2)
                else:
                    continue
                if matched:
                    copies.append(
                        {"package": package, "path": path, "kind": copy_kind(path, package),
                         "matched": matched, "same": same, "shared": shared, "similarity": similarity,
                         "of": len(packages[package]), "fixed_present": fixed_present(path, package, hints)}
                    )  # fmt: skip
    for path in archives + tarballs:
        try:
            if path.endswith(ARCHIVES):
                import zipfile

                with zipfile.ZipFile(path) as archive:
                    members = archive.namelist()
            else:
                import tarfile

                if os.path.getsize(path) > 300000000:
                    continue
                with tarfile.open(path) as archive:
                    members = archive.getnames()
        except Exception:
            continue
        for package, rels in packages.items():
            hit = archive_matches(members, rels)
            if hit and rels == [package + ".py"]:  # a module: only a member that shares its code counts
                hit = [m for m in hit if module_overlap(path, m, os.path.join(repo, rels[0])) >= 0.5]
            if hit:
                vendored = any(part in VENDOR_MARKS for part in hit[0].split("/")[:-1])
                copies.append(
                    {"package": package, "path": path + ":" + hit[0], "kind": "vendored" if vendored else "archive",
                     "matched": len(set(hit)), "same": None, "shared": len({h for h in hit if not h.endswith("__init__.py")}),
                     "similarity": None, "of": len(rels), "fixed_present": []}
                )  # fmt: skip
    return packages, copies


def flagged(copies, line_problems):
    """Reasons the repository is flagged: a copy of the package (an installed copy of the repository itself only if
    it still holds a fixed file), or the fix's lines elsewhere."""
    reasons = []
    for c in copies:
        if is_copy(c):
            reason = "%s copy of %s at %s (%d of %d files)" % (
                c["kind"],
                c["package"],
                c["path"],
                c["matched"],
                c["of"],
            )
            if c["kind"] == "installed":
                reason += " still holds " + ", ".join(c["fixed_present"])
            reasons.append(reason)
    return reasons + list(line_problems)


LINE_PROBLEMS = (
    "another copy of the fixed source",
    "an archive holds a copy",
    "a compiled copy",
    "a copy of a fixed or hidden",
)


def check_task(task, repo=REPO, root="/", line_check=None):
    """The check of one mounted task: copies of the packages of `repo` below `root`, and the fixed lines elsewhere.

    `line_check(task)` is leak_check.check by default; only the problems of LINE_PROBLEMS count here (its history
    and hidden-file problems belong to the leak check of the task, not to this one)."""
    hints, line_problems = [], []
    solution = os.path.join(task, "solution")
    patch = os.path.join(
        solution,
        "bug_patch.diff" if os.path.exists(os.path.join(solution, "bug_patch.diff")) else "solution.diff",
    )
    if os.path.exists(patch):
        hints = [line[6:].strip() for line in open(patch, errors="replace") if line.startswith("+++ b/")]
        if line_check is None:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import leak_check

            line_check = leak_check.check
        line_problems = [p for p in line_check(task)["problems"] if p.startswith(LINE_PROBLEMS)]
    packages, copies = scan(repo, hints, root)
    reasons = flagged(copies, line_problems)
    return {"packages": sorted(packages), "copies": copies, "line_problems": line_problems,
            "flagged": bool(reasons), "reasons": reasons}  # fmt: skip


def main():
    result = check_task("/task")
    print(json.dumps(result))
    return 1 if result["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
