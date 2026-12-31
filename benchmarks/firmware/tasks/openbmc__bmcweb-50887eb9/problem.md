The repository in `/app` is bmcweb, the OpenBMC web server. A helper under `redfish-core/src/utils/` publishes the
`ProductionDate` property of a Redfish resource from a build-date string read from D-Bus. A date that cannot be
parsed is reported as an internal server error.

On many systems the D-Bus build-date property exists but is empty by default. Such an empty value is not an error:
the helper must treat it as "no production date known" and return without touching the response, so that
`ProductionDate` is absent and the response status is unchanged. Invalid non-empty values keep being reported as
internal errors and valid dates keep being published as ISO 8601 date-times.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
