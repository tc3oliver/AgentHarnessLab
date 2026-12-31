The repository in `/app` is bmcweb, the OpenBMC web server. A helper under `redfish-core/src/utils/` fills the
`ProductionDate` property of a Redfish resource from a build-date string taken from D-Bus. When the string is
not a valid date it is supposed to report an internal error on the response.

That error path is broken: the error is never attached to the response being built, so the caller gets a response
with no error status and no `ProductionDate`.

Fix it so that a build date that cannot be parsed leaves `ProductionDate` out of the response and makes the response
an internal server error in the standard Redfish way. A valid build date must still be published, normalised to
an ISO 8601 date-time.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
