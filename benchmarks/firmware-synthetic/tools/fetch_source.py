"""Download a GitHub source archive at a pinned commit, check its tree hash and unpack it into the target directory.

The pin is the hash of the unpacked tree, not of the compressed archive: GitHub may compress the same tree
differently from one day to the next. The tree hash is the sha256 of the lines `<mode> <path> <sha256 of the
content>` (or `<path> -> <target>` for a symlink) of every file and symlink, sorted by path, with the archive's
leading directory removed.

    python fetch_source.py REPO COMMIT TREE_SHA256 [TARGET]     (TREE_SHA256 `-` prints the hash instead)
"""

import hashlib
import io
import sys
import tarfile
import urllib.request


def members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    found = []
    for member in archive.getmembers():
        parts = member.name.split("/", 1)
        if len(parts) == 2 and parts[1] and (member.isfile() or member.issym()):
            member.name = parts[1]
            found.append(member)
    return sorted(found, key=lambda m: m.name)


def tree_hash(archive: tarfile.TarFile, selected: list[tarfile.TarInfo]) -> str:
    lines = []
    for m in selected:
        if m.issym():
            lines.append(f"{m.name} -> {m.linkname}")
        else:
            data = archive.extractfile(m).read()  # type: ignore[union-attr]
            lines.append(f"{(m.mode & 0o111 and 'x') or '-'} {m.name} {hashlib.sha256(data).hexdigest()}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    repo, commit, expected, *rest = sys.argv[1:]
    target = rest[0] if rest else "."
    data = urllib.request.urlopen(f"https://codeload.github.com/{repo}/tar.gz/{commit}", timeout=120).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        selected = members(archive)
        found = tree_hash(archive, selected)
        if expected == "-":
            print(found)
            return
        if found != expected:
            sys.exit(f"source tree checksum mismatch: expected {expected}, got {found}")
        archive.extractall(target, members=selected, filter="data")


if __name__ == "__main__":
    main()
