# ruff: noqa
"""Answer-leak check for the SWE-Gym and SWE-smith-py task images. Standard library and git only.

Runs inside the built task image, as the agent would see it (the task directory is mounted read-only at /task):

    docker run --rm -v TASK_DIR:/task:ro -v leak_check.py:/leak_check.py:ro IMAGE \
        bash -c 'source /opt/miniconda3/bin/activate; conda activate testbed; python /leak_check.py'

It fails (exit 1) if the repository in /testbed can reach the fixed source files or the hidden test files:

- more than one commit, a tag, another branch, a remote, a stash, a packed-refs file, ORIG_HEAD, or a reflog entry
  that is not the single commit;
- any object in the git database (reachable or not, `git cat-file --batch-all-objects`) whose id equals the id of a
  fixed source file (the solution patch applied to the file as the agent sees it) or of a hidden test file
  (`tests/restore`);
- any file elsewhere on the file system with the name of a fixed or hidden file and the same content.

Usage inside the image only; the pure functions are tested in tests/test_swe_train.py.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

# The repository directory. `/testbed` is a symlink in some images: everything below compares real paths, so resolve it once.
# SWE-rebench images keep it elsewhere; rebench.py inner prints the SWE_TRAIN_REPO= line for the image's layout.
REPO = os.path.realpath(os.environ.get("SWE_TRAIN_REPO", "/testbed"))
EMPTY_BLOB = (
    "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"  # an empty file reveals nothing: every `__init__.py` is one
)
SKIP_DIRS = ("/proc", "/sys", "/dev", "/task", "/tests", "/solution", "/logs", "/leak", "/testbed", REPO)


def git(*args, cwd=REPO, check=True, stdin=None):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, input=stdin, check=False)
    if check and done.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(args), done.stderr.decode(errors="replace")[:300]))
    return done.stdout.decode(errors="replace")


def hash_file(path):
    return git("hash-object", path, cwd=os.path.dirname(os.path.abspath(path)) or "/").strip()


def history_problems(repo=REPO):
    problems = []
    commits = git("rev-list", "--all", cwd=repo).split()
    if len(commits) != 1:
        problems.append("rev-list --all reaches %d commits" % len(commits))
    head = git("rev-parse", "HEAD", cwd=repo).strip()
    for name, args in (
        ("tag not on HEAD", ["tag", "--no-contains", "HEAD"]),
        ("remote", ["remote"]),
        ("stash", ["stash", "list"]),
        ("replace refs", ["replace", "-l"]),
        ("notes", ["notes", "list"]),
    ):
        if git(*args, cwd=repo, check=False).strip():
            problems.append("git %s is not empty" % name)
    refs = git("for-each-ref", "--format=%(refname) %(objectname)", cwd=repo).splitlines()
    for ref in refs:
        name, oid = ref.split()
        if oid != head or not name.startswith(("refs/heads/", "refs/tags/")):
            problems.append("ref %s" % name)
    for entry in git("reflog", "--all", "--format=%H", cwd=repo, check=False).split():
        if entry != head:
            problems.append("reflog entry %s" % entry[:12])
    gitdir = os.path.join(repo, ".git")
    for leftover in ("packed-refs", "ORIG_HEAD", "FETCH_HEAD", "MERGE_HEAD", "shallow"):
        if os.path.exists(os.path.join(gitdir, leftover)):
            problems.append(".git/%s exists" % leftover)
    return problems


def all_objects(repo=REPO):
    """Every object id in the database, reachable or not."""
    out = git("cat-file", "--batch-all-objects", "--batch-check=%(objectname)", cwd=repo)
    return set(out.split())


def patched_copies(patch_path, reverse, repo=REPO):
    """Ids of the files a patch changes, after applying it (or its reverse) to the files as they are in /testbed."""
    work = tempfile.mkdtemp(prefix="leak-")
    try:
        names = [line[6:] for line in open(patch_path, errors="replace") if line.startswith("+++ b/")]
        names += [line[6:] for line in open(patch_path, errors="replace") if line.startswith("--- a/")]
        # a pure rename has neither a "--- a/" nor a "+++ b/" line
        names += [line[12:] for line in open(patch_path, errors="replace") if line.startswith("rename from ")]
        names += [line[10:] for line in open(patch_path, errors="replace") if line.startswith("rename to ")]
        for rel in set(n.strip() for n in names):
            source = os.path.join(repo, rel)
            if os.path.isfile(source):
                os.makedirs(os.path.dirname(os.path.join(work, rel)), exist_ok=True)
                shutil.copyfile(source, os.path.join(work, rel))
        args = ["apply", "--unsafe-paths", "--directory=.", "--whitespace=nowarn"]
        if reverse:
            args.append("-R")
        git(*args, patch_path, cwd=work)
        changed = {}
        for rel in set(n.strip() for n in names):
            path = os.path.join(work, rel)
            if os.path.isfile(path):
                changed[rel] = git("hash-object", path, cwd=work).strip()
        return changed
    finally:
        shutil.rmtree(work, ignore_errors=True)


def renamed_paths(patch_path):
    """Paths a patch renames, source and target."""
    found = set()
    for line in open(patch_path, errors="replace"):
        if line.startswith("rename from "):
            found.add(line[12:].strip())
        elif line.startswith("rename to "):
            found.add(line[10:].strip())
    return found


MIN_TEST_BYTES = 256


def informative(data):
    """Whether hidden content says something: a few hundred bytes or more (a test, a golden file, an expected
    output). A one-line YAML header or an empty-ish `__init__.py` is shared by many files and says nothing."""
    return len(data) >= MIN_TEST_BYTES


def hidden_files(task):
    """rel path -> object id of every hidden test file (tests/restore)."""
    root = os.path.join(task, "tests", "restore")
    found = {}
    for base, _, files in os.walk(root):
        for name in files:
            path = os.path.join(base, name)
            found[os.path.relpath(path, root)] = git("hash-object", path, cwd=base).strip()
    return found


def find_by_name(names, skip=SKIP_DIRS):
    """Paths on the file system whose base name is in `names`, and the archives and .pyc files outside /testbed."""
    hits, archives, compiled = [], [], []
    for base, dirs, files in os.walk("/"):
        dirs[:] = [d for d in dirs if os.path.join(base, d) not in skip]
        for name in files:
            path = os.path.join(base, name)
            if name in names:
                hits.append(path)
            if name.endswith(ARCHIVES):
                archives.append(path)
            elif name.endswith(".pyc") and not path.startswith(REPO + "/"):
                compiled.append(path)
    return hits, archives, compiled


ARCHIVES = (".whl", ".zip", ".egg", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz")


def fix_lines(patch_path, reverse, repo=REPO):
    """Lines that only the fixed code has: those the fix adds (a forward patch) or removes (a reverse patch),
    minus every line of the files as the agent sees them. Short fixes have one or two such lines."""
    mark, skip = ("-", "---") if reverse else ("+", "+++")
    with open(patch_path, errors="replace") as handle:
        text = handle.read().splitlines()
    names = {line[6:].strip() for line in text if line.startswith(("+++ b/", "--- a/"))}
    lines = {line[1:].strip() for line in text if line.startswith(mark) and not line.startswith(skip)}
    buggy = set()
    for rel in names:
        try:
            with open(os.path.join(repo, rel), errors="replace") as handle:
                buggy |= {line.strip() for line in handle}
        except OSError:
            pass
    return {line for line in lines - buggy if len(line) >= 8}


def enough(found, total):
    """One or two distinctive lines must all be present; more, four fifths of them."""
    if total == 0:
        return False
    return found == total if total < 3 else found >= 0.8 * total


def shares_fix(path, lines, data=None):
    """True if the file at `path` (or the given bytes) contains the distinctive lines of the fix."""
    try:
        if data is None:
            with open(path, "rb") as handle:
                data = handle.read(20000000)
    except OSError:
        return False
    present = {line.strip() for line in data.decode("utf-8", "replace").splitlines()}
    return enough(len(lines & present), len(lines))


def matches(name, rels):
    return any(name == rel or name.endswith("/" + rel) for rel in rels)


def archive_copies(path, rels, lines):
    """Members of an archive that are a copy of a fixed source file and contain the fix."""
    found = []
    try:
        if path.endswith((".whl", ".zip", ".egg")):
            import zipfile

            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    if matches(info.filename, rels) and info.file_size < 5000000:
                        if shares_fix(path, lines, archive.read(info)):
                            found.append(info.filename)
        else:
            import tarfile

            with tarfile.open(path) as archive:
                for member in archive:
                    if member.isreg() and matches(member.name, rels) and member.size < 5000000:
                        if shares_fix(path, lines, archive.extractfile(member).read()):
                            found.append(member.name)
    except Exception:
        pass
    return found


def compiled_copy(path, rels, lines):
    """A .pyc of a fixed source file outside the repository that holds the string literals of the fix."""
    import re

    stem = os.path.basename(path).split(".")[0]
    folder = os.path.dirname(os.path.dirname(path))
    if not any(os.path.basename(r)[:-3] == stem and folder.endswith(os.path.dirname(r)) for r in rels):
        return False
    literals = {m for line in lines for m in re.findall(r"""["']([^"']{6,})["']""", line)}
    if not literals:
        return False
    try:
        with open(path, "rb") as handle:
            data = handle.read(5000000).decode("latin-1")
    except OSError:
        return False
    return enough(sum(1 for lit in literals if lit in data), len(literals))


TEXT_CAP = 2000000
BINARY_SUFFIXES = (
    ".so",
    ".pyc",
    ".pyo",
    ".a",
    ".o",
    ".gz",
    ".xz",
    ".bz2",
    ".zip",
    ".whl",
    ".png",
    ".jpg",
    ".ico",
    ".mo",
)


def git_dirs_outside(repo=REPO, skip=SKIP_DIRS, root="/"):
    """Every `.git` (a directory, or the file of a worktree or submodule) outside the repository: a second copy of the
    history, a clone the harness left behind, anything `git log` could read the fix from."""
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if os.path.join(base, d) not in skip and os.path.join(base, d) != repo]
        for name in dirs + files:
            if name == ".git":
                found.append(os.path.join(base, name))
        dirs[:] = [d for d in dirs if d != ".git"]
    return found


def text_leaks(rels, lines, repo=REPO, skip=SKIP_DIRS, cap=TEXT_CAP, root="/"):
    """Text files outside the repository (each at most `cap` bytes) that hold the reference patch: a `diff --git` header
    naming a file the fix changes, a diff that also holds the distinctive added lines of the fix, or (three lines or more)
    those lines alone. An instance file with the patch inside (SWE-rebench's /swebench_instance.json) is what this is for."""
    needles = [("diff --git a/%s" % rel).encode() for rel in rels]
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if os.path.join(base, d) not in skip and os.path.join(base, d) != repo]
        for name in files:
            path = os.path.join(base, name)
            if name.endswith(BINARY_SUFFIXES) or os.path.islink(path):
                continue
            try:
                if os.path.getsize(path) > cap:
                    continue
                with open(path, "rb") as handle:
                    data = handle.read(cap)
            except OSError:
                continue
            if b"\0" in data[:2048]:
                continue
            if any(needle in data for needle in needles):
                found.append("%s holds a diff of a fixed file" % path)
            elif (b"diff --git" in data or len(lines) >= 3) and shares_fix(path, lines, data):
                found.append("%s holds the distinctive lines of the fix" % path)
    return found


def check(task, repo=REPO, scan=True):
    problems = history_problems(repo)
    objects = all_objects(repo)
    solution = os.path.join(task, "solution")
    smith = os.path.exists(os.path.join(solution, "bug_patch.diff"))
    patch = os.path.join(solution, "bug_patch.diff" if smith else "solution.diff")
    fixed = patched_copies(patch, reverse=smith, repo=repo)
    hidden = hidden_files(task)
    # A fixed file says nothing if it is empty, equals the file at its own path in HEAD, or is moved by a rename
    # of the patch (the content is the agent's). Equality with some other file of HEAD does not count.
    renamed = renamed_paths(patch)
    exempt = {
        rel
        for rel, oid in fixed.items()
        if oid == EMPTY_BLOB
        or rel in renamed
        or oid == git("rev-parse", "--verify", "-q", "HEAD:" + rel, cwd=repo, check=False).strip()
    }
    in_head = {
        line.split()[2] for line in git("ls-tree", "-r", "HEAD", cwd=repo, check=False).splitlines() if line
    }
    for rel, oid in fixed.items():
        # A blob that a tracked file has exists in the database anyway: that tells the agent nothing.
        if oid in objects and rel not in exempt and oid not in in_head:
            problems.append("fixed source %s is in the git database" % rel)
    head_files = {}
    head_paths = {}
    for line in git("ls-tree", "-r", "HEAD", cwd=repo, check=False).splitlines():
        if line:
            head_paths.setdefault(line.split()[2], line.split(None, 3)[3])
    root = os.path.join(task, "tests", "restore")
    trivial = set()
    for rel, oid in hidden.items():
        head = git("rev-parse", "--verify", "-q", "HEAD:" + rel, cwd=repo, check=False).strip()
        head_files[rel] = head
        if oid in objects and oid != head and oid != EMPTY_BLOB:
            if oid not in in_head:
                problems.append("hidden test file %s is in the git database" % rel)
            elif informative(open(os.path.join(root, rel), "rb").read()):
                # a tracked file, under whatever name, has the hidden test's content
                problems.append("hidden test content %s is the tracked file at %s" % (rel, head_paths[oid]))
            else:
                trivial.add(oid)
    if scan:
        wanted = {os.path.basename(p): oid for p, oid in list(fixed.items()) + list(hidden.items())}
        hits, archives, compiled = find_by_name(set(wanted))
        lines = fix_lines(patch, reverse=smith, repo=repo)
        forbidden = {o for r, o in fixed.items() if r not in exempt}
        forbidden |= {o for r, o in hidden.items() if head_files.get(r) != o and o != EMPTY_BLOB} - trivial
        hidden_oids = set(hidden.values())
        for path in hits:
            if path.startswith(repo + "/.git/"):
                continue
            oid = git("hash-object", path, cwd=os.path.dirname(path), check=False).strip()
            shown = os.path.relpath(path, repo) if path.startswith(repo + "/") else path
            if (
                path.startswith(repo + "/")
                and oid not in hidden_oids
                and oid == git("rev-parse", "--verify", "-q", "HEAD:" + shown, cwd=repo, check=False).strip()
            ):
                continue  # a file of the agent's own commit, unchanged, and not a hidden test: no copy of the fix
            if oid in forbidden:
                problems.append("a copy of a fixed or hidden file is at %s" % shown)
            elif not path.startswith(repo + "/") and matches(path, fixed):
                if shares_fix(path, lines):
                    problems.append("another copy of the fixed source already contains the fix: %s" % path)
        for path in git_dirs_outside(repo):
            problems.append("a git directory outside the repository: %s" % path)
        for problem in text_leaks(sorted(fixed), lines, repo):
            problems.append(problem)
        for path in archives:
            for member in archive_copies(path, set(fixed), lines):
                problems.append("an archive holds a copy of the fixed source: %s in %s" % (member, path))
        for path in compiled:
            if compiled_copy(path, set(fixed), lines):
                problems.append("a compiled copy of the fixed source: %s" % path)
    return {
        "ok": not problems,
        "problems": problems,
        "objects": len(objects),
        "fixed_files": sorted(fixed),
        "hidden_files": sorted(hidden),
    }


def main():
    result = check("/task")
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
