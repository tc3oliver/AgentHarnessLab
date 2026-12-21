The repository in `/app` is coreboot. The firmware configuration (`fw_config`) support in `src/lib/fw_config.c`
and `src/include/fw_config.h` lets a mainboard override fields at runtime. The current override API rewrites the
cached 64-bit value, so overriding a field overwrites `UNDEFINED_FW_CONFIG` and `fw_config_is_provisioned()`
reports `true` even when the underlying source (CBI, CBFS or VPD) is unprovisioned.

Replace the override API with one that records which bits were overridden:

- `void fw_config_mainboard_override(void);` takes the place of `fw_config_get_mainboard_override(uint64_t *)`.
  The mainboard implements it, with no argument, and the library calls it during setup when
  `CONFIG_FW_CONFIG_MAINBOARD_OVERRIDE` is set.
- `void fw_config_override_field(const struct fw_config_field *field, uint64_t value);` takes the place of
  `fw_config_value_set_field()`. It may only be called from `fw_config_mainboard_override()` (assert that), updates
  the field in the cached value and records the field's mask as overridden.
- `uint64_t fw_config_get_override_mask(void);` returns the bits overridden so far (0 if none; also 0 in builds
  without `CONFIG_FW_CONFIG`, where `fw_config_get()` returns `UNDEFINED_FW_CONFIG`).

Behaviour: overridden bits do not count towards provisioning, so `fw_config_is_provisioned()` stays `false` while
the source is unprovisioned even if fields were overridden. `fw_config_get_field()` and `fw_config_probe()` work
for an overridden field in that case and still reject the other fields as before. A device that asks to be enabled
while fw_config is unprovisioned must see the raw provisioning state. The source (CBI) is read once, during setup,
which runs on first use of `fw_config_get()` or `fw_config_get_override_mask()`.

The tests include `src/lib/fw_config.c` and reset its state directly, so it must keep these file-scope names: a
`static uint64_t fw_config_value;` (the cached value), a `static uint64_t fw_config_override_mask;` and a
`static enum` variable `fw_config_state` that has at least an enumerator `FW_CONFIG_UNINITIALIZED` meaning setup has
not run yet; name its other states yourself.

While `fw_config_mainboard_override()` runs, `fw_config_is_provisioned()` and `fw_config_get()` may be called from
inside it and must see the values read from the source, without running setup again. The setup state lives only in
`fw_config_value`, `fw_config_override_mask` and `fw_config_state`: the tests reset those three and nothing else, so
keep no other persistent state.

Also part of the same change: `struct lb_board_config` (`src/commonlib/include/commonlib/coreboot_tables.h`) gains
`lb_uint64_t fw_config_override_mask`, filled in `src/lib/coreboot_table.c` from `fw_config_get_override_mask()`.
The tests check that field's value. Removing `soc_id` and where the new field sits in the structure are not graded.
Update the remaining callers of the old API in the tree (mainboards, libpayload); that is not graded.

Host tests are the coreboot unit tests: `make build-unit-tests USE_SYSTEM_CMOCKA=0` builds them (the `tests/`
directory and the submodules are provided and are restored by the verifier), a single one runs with
`make tests/<dir>/<name>-test USE_SYSTEM_CMOCKA=0`. Do not edit the tests.
