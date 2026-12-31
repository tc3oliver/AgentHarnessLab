The repository in `/app` is bmcweb, the OpenBMC web server. The body of an incoming HTTP request is received
by a body reader class (`http/`) that is also used for multipart uploads and for bodies streamed to a file.

For an ordinary request with a body (for example one with a `Content-Length` header and no multipart
boundary) the reader receives the bytes but throws them away: the body that the request handler sees is empty even
though the client sent data. Fix the reader so that the received bytes are accumulated in the request's in-memory body
in order, so a handler sees exactly the bytes the client sent. Multipart parsing, the maximum body size check and the
file-backed behaviour must not change.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
