The repository in `/app` is bmcweb, the OpenBMC web server. Its OpenBMC Manager OEM resource
(`redfish-core/lib/openbmc/`, schemas in `redfish-core/schema/oem/openbmc/`) exposes and edits the fan-control
configuration of the thermal-control service: fan controllers, PID controllers, stepwise controllers and fan zones,
all built from the D-Bus `Configuration.Pid` family of objects.

The PID configuration interface on D-Bus has two properties the resource does not know about: `DCoefficient` (a
double, the derivative gain) and `CheckHysteresisWithSetpoint` (a bool). Add them as a new, backwards-compatible
version 1.1.0 of the OEM schema:

- Read side: for controllers backed by the PID configuration interface, publish `DCoefficient` as a number and
  `CheckHysteresisWithSetpoint` as the string `Setpoint` (true) or `Input` (false). A missing property must not make
  the request fail; it is simply left out. Other interfaces are not affected and the properties must not be
  published a second time by the generic property loop.
- Write side: creating a PID or fan controller accepts `DCoefficient` (a number, handled like the other
  coefficients) and `CheckHysteresisWithSetpoint` (`Input` becomes false, `Setpoint` becomes true; any other value
  is rejected with the standard Redfish `PropertyValueNotInList` error for that property).
- Versioning: every `@odata.type` that the OEM resource emits moves from `#OpenBMCManager.v1_0_0.Manager...` to
  `#OpenBMCManager.v1_1_0.Manager...`: the Manager OEM object itself and the Fan, FanControllers, PidControllers,
  StepwiseControllers, FanZones containers and the FanController, PidController, StepwiseController and FanZone
  entries.
- Schema: add the 1.1.0 definitions (CSDL and JSON schema, including a `HysteresisEvaluation` enumeration with the
  members `Input` and `Setpoint`) next to the existing 1.0.0 ones and install the 1.1.0 JSON schema in place of the
  1.0.0 one for this resource.

Tests are built with `meson setup build -Dtests=enabled -Db_lto=false` and run with `meson test -C build`. Do not
edit existing tests to make them pass.
