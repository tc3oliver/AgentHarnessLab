The repository in `/app` is sdbusplus, a C++ D-Bus library. `sdbusplus::exception::SdBusError` can be
constructed from a pointer to a raw `sd_bus_error` plus a prefix string. The constructor is documented as taking
ownership of that error, the way the other constructors and the rest of the library treat it.

Today it does not behave that way. After constructing an `SdBusError` from a populated `sd_bus_error`, the
caller's struct is still set and the exception holds its own duplicate of the name and message strings. Code
that relies on the transfer of ownership then leaks memory on its error paths, because nobody releases the
original. Expected: the exception takes over the error's contents (the same name pointer, no duplicate), and
the caller's `sd_bus_error` is left cleared so that freeing it afterwards is harmless.

One caller must keep working safely: the asynchronous method-call completion path builds an `SdBusError`
from the error held inside a reply message, and that message still owns its error. That path must hand the
exception an independent copy so nothing is freed twice or read after the message goes away.

Fix the library code so that these cases behave correctly and every existing behaviour is kept. The build uses meson; tests are built with `meson setup build -Dtests=enabled -Dexamples=disabled`
and run inside a D-Bus session (`dbus-run-session -- meson test -C build`). Do not edit existing tests to make
them pass.
