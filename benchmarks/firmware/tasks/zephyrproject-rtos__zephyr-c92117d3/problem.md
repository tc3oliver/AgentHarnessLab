The repository in `/app` is the Zephyr RTOS. `subsys/net/lib/http/http_server_http1.c` sends HTTP/1 responses for the HTTP server.

For responses to dynamic resources (GET and POST), a response header whose name is long, or a `Content-Type` value that is long (up to `CONFIG_HTTP_SERVER_MAX_CONTENT_TYPE_LENGTH`), can be cut off and the line is then no longer terminated by CRLF, which corrupts the rest of the response. Every header line, including the one for the content type of a response whose resource defines a content type, must reach the client in full as `<name>: <value>` followed by CRLF, whatever the length of the name or the value within the configured limits. Responses with short headers must stay byte-for-byte as they are now.

Tests run with twister on the `native_sim` board: `ZEPHYR_BASE=/app python3 scripts/twister -T <test dir> -p native_sim`. The `tests/` directory is provided and is restored by the verifier. Do not edit the tests, `scripts/` or the ztest framework.
