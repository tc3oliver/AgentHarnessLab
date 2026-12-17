The repository in `/app` is dbus-sensors, the OpenBMC daemons that publish hardware sensors on D-Bus. Its MCTP
reactor builds an I3C MCTP device from an Entity Manager configuration object, in which the `Address` property
is the target's provisioned ID, six bytes (`src/mctp/`, with the generic variant helpers in `src/`).

Entity Manager publishes that ID as an array of uint64 today and will publish it as an array of bytes once its
schema names that type. Building the device from the byte-array form currently fails, because the helper that
converts a D-Bus variant holding a numeric array to another numeric array type has no case for an array that is
already of the requested element type. Make the conversion accept that case (return the array unchanged), so that
both forms are handled identically. A configuration object with a string `Address` is still rejected with
`std::invalid_argument`, and the other conversions keep working.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false` and run inside a D-Bus session
(`dbus-run-session -- meson test -C build`). Do not edit existing tests to make them pass.
