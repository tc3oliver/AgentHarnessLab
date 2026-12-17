"""Build Harbor tasks from pinned Web-Bench projects.

    python make_tasks.py --out OUT_DIR            # generate (needs archive_sha256 in projects.yaml)
    python make_tasks.py --fill-hash              # print the archive sha256 of the pinned commit

One task per Web-Bench project: the agent starts from the project's `src-init` and must apply the project's
change requests (task-1 ... task-N) in order; the verifier runs the upstream Playwright specs on the final state.
Upstream data is downloaded and checked against a sha256 here; nothing third-party is committed. Output is
deterministic, so a tasks hash pins a profile.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NODE = "node:22-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070"

DOCKERFILE = """\
FROM {node}
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers NODE_PATH=/opt/wb/node_modules
RUN mkdir -p /opt/wb && cd /opt/wb && npm init -y >/dev/null \\
 && npm i --no-audit --no-fund @playwright/test@{playwright} serve@{serve} \\
 && npx playwright install --with-deps --only-shell chromium \\
 && apt-get install -y --no-install-recommends python3 \\
 && rm -rf /var/lib/apt/lists/* /root/.npm
COPY test-util /opt/wb/node_modules/@web-bench/test-util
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
  reporter: [['json', { outputFile: process.env.WB_REPORT || '/tmp/pw-report.json' }]],
  use: { baseURL: `http://127.0.0.1:${PORT}` },
  webServer: {
    command: `/opt/wb/node_modules/.bin/serve /app/src -p ${PORT}`,
    url: `http://127.0.0.1:${PORT}`,
    reuseExistingServer: false,
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
})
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
`/opt/pw-browsers`) and `serve` (`/opt/wb/node_modules/.bin/serve`), for trying your own checks.

## Change requests

{requests}
"""


def archive(repo: str, commit: str) -> bytes:
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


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
    data = archive(src["repo"], src["commit"])
    digest = hashlib.sha256(data).hexdigest()
    if a.fill_hash:
        print("archive_sha256:", digest)
        return
    if digest != src["archive_sha256"]:
        sys.exit(f"archive sha256 mismatch: expected {src['archive_sha256']!r}, got {digest}")
    if a.out is None:
        sys.exit("--out is required")
    tar = tarfile.open(fileobj=io.BytesIO(data))  # noqa: SIM115 - closed with the process, members read lazily
    prefix = tar.getnames()[0].split("/")[0] + "/"
    files = {m.name[len(prefix) :]: m for m in tar.getmembers() if m.isfile()}

    def read(path: str) -> bytes:
        with tar.extractfile(files[path]) as f:  # type: ignore[union-attr]
            return f.read()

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
        put(out / "environment" / "test-util", "libraries/test-util", "libraries/test-util")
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
        (out / "tests" / "test.sh").write_text(
            "#!/bin/bash\nmkdir -p /logs/verifier\necho 0 > /logs/verifier/reward.txt\npython3 /tests/verify.py\n"
        )
        (out / "solution" / "solve.sh").write_text(
            '#!/bin/bash\nset -e\nrm -rf /app/src\ncp -r "$(dirname "$0")/src" /app/src\n'
        )
        (out / "environment" / "Dockerfile").write_text(
            DOCKERFILE.format(node=NODE, playwright=meta["playwright"], serve=meta["serve"])
        )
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
        print(f"wrote {out} ({len(requests)} change requests)")


if __name__ == "__main__":
    main()
