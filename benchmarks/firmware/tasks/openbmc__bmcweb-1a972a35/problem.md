The repository in `/app` is bmcweb, the OpenBMC web server. The Redfish UpdateService builds a software inventory
resource from the D-Bus properties of a `Software.Version` object (`redfish-core/lib/`). The properties it reads are
`Version`, which is mandatory, and `Purpose`, which is deprecated in the D-Bus interface and absent on newer
firmware images.

Today the handler turns a missing `Purpose` into an internal server error and fills in nothing at all, so a perfectly
usable software object cannot be shown.

Change the handler so that:

- an object without `Purpose` is accepted: the response is not an error, it still carries `Version` and `Id`, and it
  has no `Description`;
- when `Purpose` is present the behaviour is unchanged (the `Description` is the last token of the purpose enum
  string followed by ` image`, for example `BMC image`);
- a missing `Version` is still an internal server error.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
