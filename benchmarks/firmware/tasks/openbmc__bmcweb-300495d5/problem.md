The repository in `/app` is bmcweb, the OpenBMC web server. The Redfish UpdateService accepts a firmware image
posted as the raw body of a request to its update URI. The handler (`redfish-core/lib/`) requires the
`Content-Type` request header to be `application/octet-stream`, compared ASCII case-insensitively.

At the moment, any other content type, including a missing one, gets a bare `400 Bad Request` with an empty
body, which tells the client nothing. Report these cases with the standard Redfish error messages instead (the
response status stays `400 Bad Request`, and the error body is the usual Redfish error produced by the project's
message helpers):

- no `Content-Type` header, or a header whose value is empty: the Redfish `HeaderMissing` message for the header
  named `Content-Type`;
- any other value that is not `application/octet-stream`: the Redfish `HeaderInvalid` message whose argument is
  the complete header, written as `Content-Type: <value as received>` (for example `Content-Type: application/json`);
- a correct content type continues to the normal update path unchanged, and nothing else may be started in the
  error cases.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
