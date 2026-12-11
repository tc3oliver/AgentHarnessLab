The repository in `/app` is sdbusplus, a C++ D-Bus library. `sdbusplus::message::convert_from_string` turns a
string into a `std::variant` by trying the alternatives that know how to be built from a string.

When one alternative of the variant is itself a `std::variant` (for example one that wraps a `std::string`)
and another alternative is a plain `std::string`, converting a string such as `"text"` picks the wrong
alternative: the result holds the nested variant instead of the plain string. That adds an extra variant
layer that does not exist in the D-Bus value, so a plain string value no longer keeps its wire
representation. The result should hold the plain `std::string` alternative.

Fix the library code under `include/` so that this case behaves correctly and every existing behaviour is
kept. The build uses meson; tests are built with `meson setup build -Dtests=enabled -Dexamples=disabled`
and run inside a D-Bus session (`dbus-run-session -- meson test -C build`). Do not edit existing tests to make
them pass.
