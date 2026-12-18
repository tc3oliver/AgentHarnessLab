"""Build Harbor tasks from pinned Web-Bench projects.

    python make_tasks.py --out OUT_DIR            # generate (needs archive_sha256 in projects.yaml)
    python make_tasks.py --fill-hash              # print the source tree sha256 of the pinned commit

One task per Web-Bench project: the agent starts from the project's `src-init` and must apply the project's
change requests (task-1 ... task-N) in order; the verifier runs the upstream Playwright specs on the final state.
Upstream data is downloaded and checked against a sha256 here; nothing third-party is committed. Output is
deterministic, so a tasks hash pins a profile.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NODE = "node:22-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070"

DOCKERFILE = """\
FROM {node}
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers NODE_PATH=/opt/wb/node_modules
COPY node/package.json node/package-lock.json /opt/wb/
RUN cd /opt/wb && npm ci --ignore-scripts --no-audit --no-fund \\
 && npx playwright install --with-deps --only-shell chromium \\
 && apt-get install -y --no-install-recommends python3 \\
 && useradd --create-home --shell /usr/sbin/nologin --uid 19999 wbrun \\
 && rm -rf /var/lib/apt/lists/* /root/.npm
COPY package.json /app/package.json
COPY src /app/src
WORKDIR /app
"""

TASK_TOML = """\
schema_version = "1.4"

[task]
name = "ahl-frontend/{name}"
version = "1.0.0"
authors = []
keywords = ["frontend", "web-bench"]

[metadata]
category = "frontend-feature"
modality = "text"
source = "web-bench"
repository = "{repo}"
repository_commit = "{commit}"
repository_license = "{license}"
project = "{project}"
change_requests = {n}
hidden_tests = true

[verifier]
timeout_sec = 1200.0

[agent]
timeout_sec = 3600.0

[environment]
build_timeout_sec = 1800.0
cpus = 2
memory_mb = 4096
gpus = 0
"""

CONFIG = """\
const { defineConfig, devices } = require('@playwright/test')
const PORT = process.env.WB_PORT || '3211'
module.exports = defineConfig({
  testDir: './spec',
  timeout: 8000,
  expect: { timeout: 3000 },
  fullyParallel: true,
  retries: 1,
  workers: 2,
  outputDir: process.env.WB_OUT || 'test-results',
  reporter: [['json', { outputFile: process.env.WB_REPORT || '/tmp/pw-report.json' }]],
  use: { baseURL: `http://127.0.0.1:${PORT}` },
  webServer: {
    command: `/opt/wb/node_modules/.bin/serve ${process.env.WB_SRC || '/app/src'} -p ${PORT}`,
    url: `http://127.0.0.1:${PORT}`,
    reuseExistingServer: false,
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
})
"""

# absolute paths and an empty environment: a program the agent put earlier on PATH cannot replace python3
TEST_SH = """\
#!/bin/bash
/bin/mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
exec /usr/bin/env -i /usr/bin/python3 -B -I -S /tests/verify.py
"""

INSTRUCTION = """\
# Web-Bench project: {project}

The project is a static web app in `/app/src` (served over HTTP, entry `/index.html` unless the change requests
say otherwise). The initial version of the app is already there. Apply the change requests below **in order**;
each builds on the previous ones, and earlier behaviour must keep working unless a request says to change it.

When you are done, `/app/src` is checked in headless Chromium by hidden end-to-end tests, one group per change
request. Follow element ids, class names, texts and positions given in a request exactly. Plain HTML, CSS and
JavaScript only, no build step. Do not add dependencies.

Tools in the image: Node 22, Chromium and `@playwright/test` (`NODE_PATH=/opt/wb/node_modules`; browser at
`/opt/pw-browsers`; do not modify them, the grader checks them) and `serve` (`/opt/wb/node_modules/.bin/serve`), for trying your own checks.

## Change requests

{requests}
"""


def archive(repo: str, commit: str) -> bytes:
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def extract(data: bytes) -> dict[str, bytes]:
    """Regular files of a source archive, keyed by path without the top directory."""
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar.getmembers():
            if member.isfile():
                handle = tar.extractfile(member)
                assert handle is not None
                files[member.name.split("/", 1)[1]] = handle.read()
    return files


def tree_hash(files: dict[str, bytes]) -> str:
    """sha256 over sorted `path<TAB>sha256(content)` lines: independent of how the archive was compressed."""
    lines = "".join(f"{p}\t{hashlib.sha256(files[p]).hexdigest()}\n" for p in sorted(files))
    return hashlib.sha256(lines.encode()).hexdigest()


def modules_manifest() -> dict[str, object]:
    """Manifest of the pinned Node packages, the node binary and the browser binary, from `npm ci` and
    `playwright install` inside the pinned Node image.

    Running in the image that the tasks use makes the result independent of the host's OS and npm version.
    """
    spec = importlib.util.spec_from_file_location("frontend_verify", HERE / "verify.py")
    assert spec and spec.loader
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("package.json", "package-lock.json"):
            shutil.copy(ROOT / "node" / name, tmp)
        Path(tmp, "out").mkdir()
        script = (
            "cd /w && npm ci --ignore-scripts --no-audit --no-fund >/dev/null"
            " && PLAYWRIGHT_BROWSERS_PATH=/w/browsers node_modules/.bin/playwright install --only-shell chromium >&2"
            " && sha256sum /usr/local/bin/node $(find /w/browsers -name chrome-headless-shell -type f)"
        )
        run = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-u",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "HOME=/tmp",
                "-v",
                f"{tmp}:/w",
                NODE,
                "sh",
                "-c",
                script,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        binaries = {}
        for line in run.stdout.splitlines():
            digest, path = line.split(None, 1)
            binaries[path.replace("/w/browsers", verify.BROWSERS, 1)] = digest
        if verify.NODE not in binaries or len(binaries) != 2:
            sys.exit(f"expected the node and one browser binary, got {sorted(binaries)}")
        return {"modules": verify.snapshot(Path(tmp) / "node_modules"), "binaries": binaries}


def read_requests(raw: str, is_jsonl: bool) -> list[tuple[str, str]]:
    """(id, text) of task-1..task-N, from the bytes of tasks.jsonl or tasks.yml."""
    rows = (
        [json.loads(line) for line in raw.splitlines() if line.strip()] if is_jsonl else yaml.safe_load(raw)
    )
    out = [(str(r["id"]), str(r["description"]).strip()) for r in rows if str(r["id"]).startswith("task-")]
    return sorted(out, key=lambda t: int(t[0].split("-")[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fill-hash", action="store_true")
    a = ap.parse_args()
    meta = yaml.safe_load((ROOT / "projects.yaml").read_text())
    src = meta["source"]
    files = extract(archive(src["repo"], src["commit"]))
    digest = tree_hash(files)
    if a.fill_hash:
        print("tree_sha256:", digest)
        return
    if digest != src["tree_sha256"]:
        sys.exit(f"source tree sha256 mismatch: expected {src['tree_sha256']!r}, got {digest}")
    if a.out is None:
        sys.exit("--out is required")
    manifest = json.dumps(modules_manifest(), indent=0, sort_keys=True) + "\n"

    def read(path: str) -> bytes:
        return files[path]

    def under(directory: str) -> list[str]:
        return sorted(p for p in files if p.startswith(directory + "/"))

    for project in meta["projects"]:
        pdir = f"projects/{project}"
        name = f"ahl-fe-webbench-{project}"
        out = a.out / name
        if out.exists():
            shutil.rmtree(out)
        for d in ("environment", "solution", "tests/spec"):
            (out / d).mkdir(parents=True)

        def put(dest: Path, directory: str, rel_to: str) -> None:
            for p in under(directory):
                target = dest / p[len(rel_to) + 1 :]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(read(p))

        is_jsonl = f"{pdir}/tasks.jsonl" in files
        requests = read_requests(read(f"{pdir}/tasks.{'jsonl' if is_jsonl else 'yml'}").decode(), is_jsonl)
        specs = {Path(p).name for p in under(f"{pdir}/test")}
        missing = [i for i, _ in requests if f"{i}.spec.js" not in specs]
        if missing or not requests:
            sys.exit(f"{project}: no spec for {missing or 'any request'}")

        put(out / "environment" / "src", f"{pdir}/src-init", f"{pdir}/src-init")
        put(out / "tests" / "test-util", "libraries/test-util", "libraries/test-util")
        (out / "tests" / "node_modules.manifest.json").write_text(manifest)
        shutil.copytree(ROOT / "node", out / "environment" / "node")
        put(out / "solution" / "src", f"{pdir}/src", f"{pdir}/src")
        put(out / "tests" / "spec", f"{pdir}/test", f"{pdir}/test")
        (out / "tests" / "UPSTREAM_LICENSE").write_bytes(read("LICENSE.md"))
        (out / "tests" / "playwright.config.cjs").write_text(CONFIG)
        # upstream specs run next to the project's package.json (ESM or CommonJS) and read ../src
        module = json.loads(read(f"{pdir}/package.json")).get("type", "commonjs")
        (out / "tests" / "package.json").write_text(json.dumps({"private": True, "type": module}) + "\n")
        # specs import project files (nodejs/index.js) and Node needs the module type of /app
        (out / "environment" / "package.json").write_text(
            json.dumps({"private": True, "type": module}) + "\n"
        )
        shutil.copy(HERE / "verify.py", out / "tests" / "verify.py")
        shutil.copy(HERE / "strays.py", out / "tests" / "strays.py")
        (out / "tests" / "test.sh").write_text(TEST_SH)
        (out / "solution" / "solve.sh").write_text(
            '#!/bin/bash\nset -e\nrm -rf /app/src\ncp -r "$(dirname "$0")/src" /app/src\n'
        )
        (out / "environment" / "Dockerfile").write_text(DOCKERFILE.format(node=NODE))
        numbered = "\n\n".join(f"### {i + 1}\n\n{text}" for i, (_, text) in enumerate(requests))
        (out / "instruction.md").write_text(INSTRUCTION.format(project=project, requests=numbered))
        (out / "task.toml").write_text(
            TASK_TOML.format(
                name=name,
                repo=src["repo"],
                commit=src["commit"],
                license=src["license"],
                project=project,
                n=len(requests),
            )
        )
        for f in ("solution/solve.sh", "tests/test.sh"):
            (out / f).chmod(0o755)
        # every shipped test file, pinned: the verifier refuses extra, missing or changed files in /tests
        shipped = {
            p.relative_to(out / "tests").as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((out / "tests").rglob("*"))
            if p.is_file()
        }
        (out / "tests" / "tests.manifest.json").write_text(
            json.dumps({"files": shipped}, indent=0, sort_keys=True) + "\n"
        )
        print(f"wrote {out} ({len(requests)} change requests)")


if __name__ == "__main__":
    main()
