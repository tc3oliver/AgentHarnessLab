The repository in `/app` is bmcweb, the OpenBMC web server. The Redfish UpdateService accepts multipart firmware
updates, where one form part carries the update parameters as a JSON document (`redfish-core/lib/`). The function
that parses that part returns "no result" when the document is not valid JSON, but says nothing on the
response, so the client gets a response that looks successful or empty instead of an error.

Make an invalid JSON document in the update-parameters part report the standard Redfish `MalformedJSON` error
(HTTP 400 Bad Request) on the response. The function must still return "no result" in that case, and valid
parameters behave as before.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
