The repository in `/app` is sdbusplus, a C++ D-Bus library with a code generator (`tools/`, YAML under
`yaml/`) that produces error and event classes. Two things are unsatisfactory.

1. Constructors of generated errors/events take each metadata value preceded by a tag argument that merely
   repeats the field name. Callers should pass only the plain values, in declaration order, for example
   `Error(EnumOne::OneA, sdbusplus::object_path("/a/b/"))`.
2. The "invalid enum string" failure is a hand-written exception class. It should instead be an ordinary
   generated internal error with D-Bus name `xyz.openbmc_project.sdbusplus.Error.InvalidEnumString`, defined
   in YAML like other errors (interface `xyz.openbmc_project.sdbusplus.Error`, file
   `include/yaml/xyz/openbmc_project/sdbusplus/Error.events.yaml`, wired into the generated-header meson files and
   the `yaml_selected_subdirs` list the same way the other generated interfaces are), available as
   `sdbusplus::error::xyz::openbmc_project::sdbusplus::Error::InvalidEnumString` from the generated header
   `<xyz/openbmc_project/sdbusplus/Error/event.hpp>`. Every place that reports an invalid string-to-enum
   conversion (message reads, generated enum conversion helpers, JSON decoding) must throw this type, and when
   such an error crosses D-Bus the client side must rethrow this same type. The old name
   `sdbusplus::exception::InvalidEnumString` must remain as an alias of the new type, and including
   `<sdbusplus/exception.hpp>` alone must still give a complete type.

Make the change in the library, generator templates and YAML. The build uses meson; tests are built with
`meson setup build -Dtests=enabled -Dexamples=disabled` and run inside a D-Bus session
(`dbus-run-session -- meson test -C build`). Do not edit existing tests to make them pass.
