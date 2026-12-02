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

REPO = "/testbed"
SKIP_DIRS = ("/proc", "/sys", "/dev", "/task", "/tests", "/solution", "/logs", "/leak")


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
    """Paths on the file system whose base name is in `names`."""
    hits = []
    for base, dirs, files in os.walk("/"):
        dirs[:] = [d for d in dirs if os.path.join(base, d) not in skip]
        for name in files:
            if name in names:
                hits.append(os.path.join(base, name))
    return hits


def fix_lines(patch_path, reverse):
    """Distinctive lines the fix adds: the added lines of a forward patch, the removed ones of a reverse patch."""
    mark, skip = ("-", "---") if reverse else ("+", "+++")
    with open(patch_path, errors="replace") as handle:
        lines = [line[1:].strip() for line in handle if line.startswith(mark) and not line.startswith(skip)]
    return {line for line in lines if len(line) > 25}


def shares_fix(path, lines, threshold=0.8):
    """True if the file at `path` contains most of the lines of the fix (a copy of the fixed source)."""
    if len(lines) < 3:
        return False
    try:
        with open(path, errors="replace") as handle:
            present = {line.strip() for line in handle}
    except OSError:
        return False
    return len(lines & present) >= threshold * len(lines)


def check(task, repo=REPO, scan=True):
    problems = history_problems(repo)
    objects = all_objects(repo)
    solution = os.path.join(task, "solution")
    smith = os.path.exists(os.path.join(solution, "bug_patch.diff"))
    patch = os.path.join(solution, "bug_patch.diff" if smith else "solution.diff")
    fixed = patched_copies(patch, reverse=smith, repo=repo)
    hidden = hidden_files(task)
    for rel, oid in fixed.items():
        if oid in objects:
            problems.append("fixed source %s is in the git database" % rel)
    head_files = {}
    for rel, oid in hidden.items():
        head = git("rev-parse", "--verify", "-q", "HEAD:" + rel, cwd=repo, check=False).strip()
        head_files[rel] = head
        if oid in objects and oid != head:
            problems.append("hidden test file %s is in the git database" % rel)
    if scan:
        wanted = {os.path.basename(p): oid for p, oid in list(fixed.items()) + list(hidden.items())}
        hits = [h for h in find_by_name(set(wanted)) if not h.startswith(repo + "/.git/")]
        lines = fix_lines(patch, reverse=smith)
        forbidden = set(fixed.values()) | {o for r, o in hidden.items() if head_files.get(r) != o}
        for path in hits:
            oid = git("hash-object", path, cwd=os.path.dirname(path), check=False).strip()
            shown = os.path.relpath(path, repo) if path.startswith(repo + "/") else path
            if oid in forbidden:
                problems.append("a copy of a fixed or hidden file is at %s" % shown)
            elif not path.startswith(repo + "/") and any(path.endswith("/" + rel) for rel in fixed):
                if shares_fix(path, lines):
                    problems.append("another copy of the fixed source already contains the fix: %s" % path)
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
