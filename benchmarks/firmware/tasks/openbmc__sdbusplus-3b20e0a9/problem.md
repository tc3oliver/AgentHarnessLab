The repository in `/app` is sdbusplus, a C++ D-Bus library with a code generator that produces both
synchronous and asynchronous (`aserver`) server bindings from interface YAML files. An interface can declare
enumerations and use them as method parameters or property types, and the wire format carries them as strings.

With the generated asynchronous server bindings, a remote client that calls a method (or sets a property) whose
parameter is an enumeration, passing a string that is not one of the enumeration's values, makes the server
fail with an unhandled error instead of replying. A misbehaving or malicious client can therefore take the
service down. The user's method handler must never be invoked in this case.

Expected: the server stays up and the client's call fails with a normal D-Bus error reply, the same error the
other generated server code uses for an invalid enumeration string. Methods with several parameters, and
property setters, must be handled too.

Fix the generator code under `tools/` so that the generated asynchronous server code behaves this way and
every existing behaviour is kept. The build uses meson; tests are built with `meson setup build -Dtests=enabled -Dexamples=disabled`
and run inside a D-Bus session (`dbus-run-session -- meson test -C build`). Do not edit existing tests to make
them pass.
