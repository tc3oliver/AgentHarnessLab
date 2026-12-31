The repository in `/app` is bmcweb, the OpenBMC web server. The OpenBMC Manager OEM resource (`redfish-core/lib/openbmc/`)
lists the fan-control PID zones found in the D-Bus managed objects of the thermal-control service. For each zone it
publishes a `Chassis` link (`@odata.id` of the form `/redfish/v1/Chassis/<id>`).

The link is currently guessed from the last component of the zone's own object path, which is only right by
coincidence, and yields a bogus link such as `/redfish/v1/Chassis/%23IllegalValue` when the path has no filename.

Derive it from the data instead. Among the same managed objects, the objects that implement a chassis inventory
interface (the project's existing chassis helper already lists which interfaces count as chassis) are the chassis
paths. The zone's chassis is the nearest ancestor of the zone's object path that is a chassis path, and the link uses
that chassis path's last component (zone `/xyz/chassis/MyChassis/Zone0` with a chassis object
`/xyz/chassis/MyChassis` gives `/redfish/v1/Chassis/MyChassis`). If no ancestor is a chassis, the zone has no
`Chassis` property at all. The rest of the PID/zone output stays unchanged.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
