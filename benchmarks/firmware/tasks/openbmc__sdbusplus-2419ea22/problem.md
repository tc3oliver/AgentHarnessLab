The repository in `/app` is sdbusplus, a C++ D-Bus library. Its `sdbusplus::message::object_path` type
joins path components with `operator/` and `operator/=`.

Joining with an empty component produces an invalid object path. For example, appending an empty string to
a valid path such as `/xyz/openbmc_project` must leave the path valid and unchanged, and formatting an
empty `object_path` must not produce invalid output. Today these cases yield a malformed path.

Fix the library code under `src/` so that these cases behave correctly and every existing behaviour is
kept. The build uses meson; tests are built with `meson setup build -Dtests=enabled -Dexamples=disabled`
and run inside a D-Bus session (`dbus-run-session -- meson test -C build`). Do not edit existing tests to make
them pass.
