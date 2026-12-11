The repository in `/app` is sdbusplus, a C++ D-Bus library. Its `sdbusplus::message::object_path` type
joins path components with `operator/` and `operator/=`.

Joining with an empty component silently produces a malformed object path. The required behaviour is: joining
an `object_path` with an empty string through `operator/` or `operator/=` must throw `std::invalid_argument`
instead of returning a path, and so must building an `object_path` from a format whose last argument is an
empty string, for example `object_path("/xyz/", "")`. Joining with non-empty components keeps working as before.

Fix the library code under `src/` so that these cases behave correctly and every existing behaviour is
kept. The build uses meson; tests are built with `meson setup build -Dtests=enabled -Dexamples=disabled`
and run inside a D-Bus session (`dbus-run-session -- meson test -C build`). Do not edit existing tests to make
them pass.
