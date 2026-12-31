The repository in `/app` is sdbusplus, a C++ D-Bus library. Applications often need to build an object path
from a constant prefix plus one or more variable parts, and today they must create a path first and then
append to it step by step with `operator/=`, which prevents the result from being `const`.

Add support for constructing a `sdbusplus::message::object_path` directly from a base path (a string-like
value or an existing object path) followed by one or more further segments, for example
`object_path("/xyz/openbmc_project", "inventory")` or `object_path("/xyz/openbmc_project/", "software", id)`.
The result must be identical to what appending each segment in order with `operator/=` produces: exactly one
`/` between components whether or not the base ends in `/`, segments escaped the same way as `operator/=`
escapes them, and an empty segment handled exactly as `operator/=` handles it. The existing single-argument constructors
keep their meaning.

Make the change in the library code under `src/` or `include/`. The build uses meson; tests are built with
`meson setup build -Dtests=enabled -Dexamples=disabled` and run inside a D-Bus session
(`dbus-run-session -- meson test -C build`). Do not edit existing tests to make them pass.
