The repository in `/app` is coreboot. The firmware configuration (`fw_config`) support in `src/lib/fw_config.c`
and `src/include/fw_config.h` lets a mainboard override fields at runtime. The current override API rewrites the
cached 64-bit value, so an override overwrites `UNDEFINED_FW_CONFIG` and `fw_config_is_provisioned()` reports
`true` even when the underlying source (CBI, CBFS or VPD) is unprovisioned.

Replace it with an API that tracks which bits were overridden:

- `void fw_config_mainboard_override(void);` replaces `fw_config_get_mainboard_override(uint64_t *)`. It is
  implemented by the mainboard (no argument) and is called once, during setup, when
  `CONFIG_FW_CONFIG_MAINBOARD_OVERRIDE` is set.
- `void fw_config_override_field(const struct fw_config_field *field, uint64_t value);` replaces
  `fw_config_value_set_field()`. It may only be called from `fw_config_mainboard_override()` (assert that setup is
  in the override phase), writes the field into the cached value and ORs `field->mask` into an override mask.
- `uint64_t fw_config_get_override_mask(void);` returns that mask (0 when nothing was overridden; the stub for
  builds without `CONFIG_FW_CONFIG` returns 0, and `fw_config_get()` there returns `UNDEFINED_FW_CONFIG`).
- `fw_config_is_provisioned()` ignores the overridden bits: it is true when `fw_config_get() & ~mask` differs from
  `UNDEFINED_FW_CONFIG & ~mask`, with `mask = fw_config_get_override_mask()`.
- `fw_config_get_field()` and `fw_config_probe()` accept a field when fw_config is provisioned or when the field's
  mask intersects the override mask, and reject it otherwise as before. A device that wants to be enabled while
  fw_config is unprovisioned must check the raw provisioning state (ignoring overrides).

Setup state in `src/lib/fw_config.c` is kept in file-scope variables that the tests inspect and reset directly:
`static uint64_t fw_config_value;`, `static uint64_t fw_config_override_mask;` and
`static enum fw_config_state fw_config_state;` with the enumerators `FW_CONFIG_UNINITIALIZED`,
`FW_CONFIG_IN_OVERRIDE` and `FW_CONFIG_INITIALIZED`. Setup runs on first use of `fw_config_get()` or
`fw_config_get_override_mask()`: it reads the source, then, if the mainboard override is enabled, moves to
`FW_CONFIG_IN_OVERRIDE`, calls `fw_config_mainboard_override()`, and ends in `FW_CONFIG_INITIALIZED`.

The coreboot table board record `struct lb_board_config` (`src/commonlib/include/commonlib/coreboot_tables.h`)
drops its `uint32_t soc_id` field and gains `lb_uint64_t fw_config_override_mask` in its place; fill it in
`src/lib/coreboot_table.c` from `fw_config_get_override_mask()` (and update the libpayload copy of the structure
and its reader). Update all mainboards that use the old API (`google/bluey`, `google/calypso`,
`google/rauru` sapphire, `google/skywalker`) and remove the zeroing of the whole fw_config value they did when
unprovisioned.

Host tests are the coreboot unit tests: `make build-unit-tests USE_SYSTEM_CMOCKA=0` builds them (the `tests/`
directory and the submodules are provided and are restored by the verifier), a single one runs with
`make tests/<dir>/<name>-test USE_SYSTEM_CMOCKA=0`. Do not edit the tests.
