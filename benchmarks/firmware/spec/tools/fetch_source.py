"""Download a GitHub source archive at a pinned commit, check the sha256 of its extracted tree (sorted path and
content lines, independent of how GitHub compressed the archive) and unpack it into the target directory."""

import hashlib
import io
import sys
import tarfile
import urllib.request

repo, commit, tree_sha256, target = sys.argv[1:5]
data = urllib.request.urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(data)) as archive:
    members = [m for m in archive.getmembers() if "/" in m.name and m.isfile()]
    lines = ""
    for member in sorted(members, key=lambda m: m.name.split("/", 1)[1]):
        handle = archive.extractfile(member)
        content = handle.read() if handle else b""
        lines += f"{member.name.split('/', 1)[1]}\t{hashlib.sha256(content).hexdigest()}\n"
    found = hashlib.sha256(lines.encode()).hexdigest()
    if found != tree_sha256:
        sys.exit(f"source tree checksum mismatch: expected {tree_sha256}, got {found}")
    kept = []
    for member in archive.getmembers():
        parts = member.name.split("/", 1)
        if len(parts) == 2 and parts[1]:
            member.name = parts[1]
            kept.append(member)
    archive.extractall(target, members=kept, filter="data")
