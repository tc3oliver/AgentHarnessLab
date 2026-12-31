"""Strip every `if (...) { return PLDM_ERROR...; }` validation block from a C file: a happy-path-only variant.

    python mutant.py IN.c OUT.c

Used as a control: the visible tests still pass on the result, the hidden ones must not.
"""

import re
import sys
from pathlib import Path

PRAGMAS = "".join(
    f'#pragma GCC diagnostic ignored "-W{w}"\n'
    for w in ("unused-parameter", "unused-variable", "unused-but-set-variable")
)
BLOCK = re.compile(r"\n[ \t]*if \((?:[^{}]|\n)*?\) \{\n[ \t]*return PLDM_ERROR[A-Z_]*;\n[ \t]*\}\n")

source = Path(sys.argv[1]).read_text()
removed = 0
while True:
    source, count = BLOCK.subn("\n", source)
    if not count:
        break
    removed += count
Path(sys.argv[2]).write_text(PRAGMAS + source)
print(f"removed {removed} validation blocks", file=sys.stderr)
