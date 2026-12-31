The repository in `/app` is bmcweb, the OpenBMC web server. Its HTTP/2 support wraps nghttp2 in a thin adapter and
drives it from an HTTP/2 connection class (`http/`). Two memory-safety defects exist in how outgoing bytes are
produced and written.

1. The adapter's `memSend()` returns a span over the bytes nghttp2 wants to send. When nghttp2 reports a failure
   (for example a fatal error from a response body read callback) the negative error code is converted to an
   unsigned size, so the caller receives a non-null span of an enormous length. A failure, a zero-length result, or a
   result that carries a null data pointer must all come back as an empty span with a null data pointer, and a
   failure must be logged.

2. The connection starts an asynchronous socket write from what `memSend()` returned. If more frames are
   serialised on the same session while that write is still in flight (for example because a peer message queued
   more output), the bytes the peer receives for the pending write get corrupted. The peer must receive exactly the
   frames that were serialised when the write was started, whatever the session does meanwhile.

Fix the library code under `http/` so that both defects are gone and existing behaviour is unchanged.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
