The repository in `/app` is the Zephyr RTOS. `drivers/modem/modem_cellular.c` is the cellular modem driver; with on-demand connect the modem is brought up and then waits, with the periodic script running, until an application asks it to dial.

While the modem waits like that, `cellular_get_signal()` returns `-ENODATA`, so an application that wants to read the signal strength before deciding to dial cannot. The signal must be readable in that state like it is once the modem is registered. Nothing else about on-demand connect changes.

Tests run with twister on the `native_sim` board: `ZEPHYR_BASE=/app python3 scripts/twister -T <test dir> -p native_sim`. The `tests/` directory is provided and is restored by the verifier. Do not edit the tests, `scripts/` or the ztest framework.
