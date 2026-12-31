The repository in `/app` is bmcweb, the OpenBMC web server. The Redfish sensor code (`redfish-core/include/utils/`
and `redfish-core/lib/`) maps D-Bus sensors, which live under `/xyz/openbmc_project/sensors/<type>/<name>`, to Redfish
`Sensor` resources. A small set of helpers derives the Redfish sensor id from the D-Bus type and name, splits an id
back into type and name, and maps the type to a Redfish reading unit and a Redfish `ReadingType`.

OpenBMC now has a sensor type `rotational_position` (an angle, for example of a motorised flap), and bmcweb does not
know it: such sensors cannot be named or described. Add support for it in the id, unit and reading-type helpers:

- Sensor id: like other types the id is `<type with underscores removed>_<name>`, except that for this type the prefix
  is `rotation` (so name `rot0_0` gets the id `rotation_rot0_0`). Splitting an id whose prefix is `rotation`
  returns the type `rotational_position` and the rest of the id as the name (`rotation_foo_1` gives type
  `rotational_position`, name `foo_1`), the same way `fantach` and `fanpwm` ids are mapped back to `fan_tach` and
  `fan_pwm`.
- Units: `rad`.
- Reading type: the Redfish `RotationalPosition` reading type.

Other types, and unknown types (empty unit, `Invalid` reading type), behave as before.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
