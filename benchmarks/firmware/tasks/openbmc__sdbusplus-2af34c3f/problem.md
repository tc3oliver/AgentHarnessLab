The repository in `/app` is sdbusplus, a C++ D-Bus library. Its `sdbusplus::object_path` type supports
appending a component with `operator/=` (and `operator/`). Appending an empty string is rejected with a
`std::invalid_argument` exception.

When this exception escapes in a daemon, the only diagnostic is a generic message that says an empty string
was appended, with no hint about which path the append was attempted on. That makes it very hard to find the
offending call site from a log or a crash report.

The exception should still be thrown for an empty append, but its `what()` text must identify the path that
was being appended to, so that the failing object path appears in the message. Behaviour for non-empty
appends must not change.

Fix the library code under `src/`. The build uses meson; tests are built with
`meson setup build -Dtests=enabled -Dexamples=disabled` and run inside a D-Bus session
(`dbus-run-session -- meson test -C build`). Do not edit existing tests to make them pass.
