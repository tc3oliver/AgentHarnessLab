The repository in `/app` is the Zephyr RTOS. `subsys/net/lib/http/http_server_http2.c` parses the HTTP/2 frames the HTTP server receives.

A HEADERS frame with the PADDED flag and a frame length of zero has no room for its Pad Length field, and a HEADERS frame with the PRIORITY flag and a frame length below five bytes has no room for the priority fields; today the parser subtracts the field sizes from the frame length, the result wraps around, and the server waits for a payload of several gigabytes. Both must be treated as malformed frames: the server ends the connection (the client sees it closed) instead of waiting. Well-formed frames, including padded and priority frames that are long enough, are handled as before.

Tests run with twister on the `native_sim` board: `ZEPHYR_BASE=/app python3 scripts/twister -T <test dir> -p native_sim`. The `tests/` directory is provided and is restored by the verifier. Do not edit the tests, `scripts/` or the ztest framework.
