"""Like fetch_source.py, but drops absolute symlinks (EDK II ships EmulatorPkg/Unix/Host/X11IncludeHack
-> /usr/include/X11, which the safe extraction filter rejects). Nothing else is relaxed."""

import hashlib
import io
import sys
import tarfile
import urllib.request

repo, commit, sha256, target = sys.argv[1:5]
data = urllib.request.urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=120).read()
found = hashlib.sha256(data).hexdigest()
if found != sha256:
    sys.exit(f"archive checksum mismatch: expected {sha256}, got {found}")


def safe(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
    if member.issym() and member.linkname.startswith("/"):
        return None
    return tarfile.data_filter(member, path)


with tarfile.open(fileobj=io.BytesIO(data)) as archive:
    members = []
    for member in archive.getmembers():
        parts = member.name.split("/", 1)
        if len(parts) == 2 and parts[1]:
            member.name = parts[1]
            members.append(member)
    archive.extractall(target, members=members, filter=safe)  # noqa: S202
