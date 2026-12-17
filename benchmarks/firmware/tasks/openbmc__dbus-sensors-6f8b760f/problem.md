The repository in `/app` is dbus-sensors, the OpenBMC daemons that publish hardware sensors on D-Bus. The MCTP
reactor (`src/mctp/`) builds I2C, I3C and USB MCTP devices from Entity Manager configuration objects, parsing the
numeric fields (`Address`, `Bus`, `Interface`) from strings. A malformed configuration is meant to be rejected
with `std::invalid_argument`; the USB device already rejects trailing characters in its interface index.

The I2C device (address and bus) and the I3C device (bus) accept a value with trailing junk, for example the
address `29junk` or the bus `1junk`, because only the start of the string is parsed. Make them reject any value
that is not entirely consumed by the number parser, with the same `std::invalid_argument` as for other bad values.
Well-formed configurations behave as before.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false` and run inside a D-Bus session
(`dbus-run-session -- meson test -C build`). Do not edit existing tests to make them pass.
