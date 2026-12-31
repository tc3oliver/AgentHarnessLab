The repository in `/app` is bmcweb, the OpenBMC web server. When it serves a PCIe device it builds one Redfish
`PCIeFunction` resource per function from the D-Bus properties of the device. Two of these properties,
the function type and the device class, are free-form strings on D-Bus, but in the Redfish schema they are enumerations.

Today any non-empty string is copied into the response as is, so a D-Bus value that is not a legal Redfish
enumeration member (for example `Logical`, or `Mass Storage Controller` with spaces instead of the schema's
`MassStorageController`) produces an invalid Redfish resource.

Change the function-property handling under `redfish-core/lib/` so that:

- `FunctionType` and `DeviceClass` are published only when the D-Bus string is exactly a member of the matching
  Redfish `PCIeFunction` enumeration (`Physical` and `MassStorageController` are valid examples). They are emitted as
  the enum value.
- An empty string, the generated placeholder `Invalid`, or any other string that is not an enumeration member leaves
  the property out of the response entirely.
- All other function properties behave exactly as before.

Tests are built with `meson setup build -Dtests=enabled -Dwerror=false -Db_lto=false` and `ninja -j 4 -C build` (more
jobs can run out of memory), and run with `meson test -C build`. Do not
edit existing tests to make them pass.
