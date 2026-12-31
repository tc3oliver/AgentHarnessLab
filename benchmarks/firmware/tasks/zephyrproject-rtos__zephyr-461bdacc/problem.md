The repository in `/app` is the Zephyr RTOS. The I2S devicetree aliases are named after their users rather than their purpose (`i2s-codec-tx`, `i2s-codec-rx`, `i2s-tx`, `i2s-rx`, `i2s-node0`, `i2s-node1`). Rename them to the pattern `i2s-<direction><n>` everywhere they are defined or used (boards under `boards/`, board overlays, drivers samples and Bluetooth audio samples):

- `i2s-codec-tx` and `i2s-tx` become `i2s-tx0`; `i2s-codec-rx` and `i2s-rx` become `i2s-rx0`.
- `i2s-node0` becomes `i2s-rxtx0` where it names one full-duplex device; where `i2s-node0` and `i2s-node1` name two separate devices they become `i2s-rx0` and `i2s-tx0`.
- An instance that is half-duplex (the STM32 SPI/I2S ones) is named by both `i2s-rx0` and `i2s-tx0`, pointing at the same node.

The code that looks the aliases up (`DT_ALIAS(...)`, Kconfig and the READMEs) must use the new names, and add a note to the migration guide. The tests under `tests/drivers/i2s` and `tests/boards` use the new names on the `native_sim` board, whose I2S devices (the full-duplex one and the transmit-only one) must be reachable under them; the old names are gone.

Tests run with twister on the `native_sim` board: `ZEPHYR_BASE=/app python3 scripts/twister -T <test dir> -p native_sim`. The `tests/` directory is provided and is restored by the verifier. Do not edit the tests, `scripts/` or the ztest framework.
