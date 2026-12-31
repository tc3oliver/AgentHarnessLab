The repository in `/app` is bmcweb, the OpenBMC web server. When a client sends `Accept-Encoding: zstd`, the
function that completes a response (`http/`) compresses the body in place. The response body can either be an
in-memory string or an open file that is streamed to the client.

For a response whose body is an open file, compression currently reads the (empty) in-memory string, replaces the body
and, as a side effect, closes the open file, so the client receives nothing. Compression must only be attempted
for in-memory bodies. When the body is an open file, leave the response completely unchanged: the file stays open
and its content is still what gets sent. Bodies held in memory are compressed exactly as before.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
