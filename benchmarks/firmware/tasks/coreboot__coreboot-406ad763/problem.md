The repository in `/app` is coreboot. The AMD common ACPI code (`src/soc/amd/common/block/acpi/madt.c`) writes the
Multiple APIC Description Table (MADT) and, for every PCI domain, probes the domain's I/O APIC resource.

This includes domains that platform discovery has disabled, so the code reads hardware that is not there. Skip
disabled domains (judged by the device's `enabled` state, as `is_dev_enabled()` does) without probing their I/O APIC resource, and keep the existing handling of enabled domains
unchanged. Use only the helpers the file already uses: the test supplies just the I/O APIC resource probe and the
MADT I/O APIC entry writer.

Host tests are the coreboot unit tests: `make build-unit-tests USE_SYSTEM_CMOCKA=0` builds them (the `tests/` directory and the submodules are provided and are restored by the verifier), a single one runs with `make tests/<dir>/<name>-test USE_SYSTEM_CMOCKA=0`. Do not edit the tests.
