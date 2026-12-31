The repository in `/app` is bmcweb, the OpenBMC web server. The JSON request parser (`http/`) is a streaming parser
that protects the BMC from oversized documents: besides a nesting-depth limit it counts every value it sees and
rejects the document once the count exceeds a fixed maximum. Scalars and array elements count as one value each, and
for objects the keys and the values are counted separately (so an object with N members counts as 2N).

The current maximum is 2000 values. Telemetry report definitions with many metrics legitimately exceed that.
Raise the limit to 5000 values. A document with exactly 5000 values must parse, one with 5001 must be rejected; for
a flat object that means 2500 members is rejected and 2499 is accepted. The depth limit and every other behaviour
of the parser stay as they are.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
