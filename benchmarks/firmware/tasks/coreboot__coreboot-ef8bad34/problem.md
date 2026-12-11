The repository in `/app` is coreboot. `src/lib/spd_cache.c` keeps a cache of memory SPD data in the
`RW_SPD_CACHE` flash region and `update_spd_cache()` rewrites it.

The only size check is at build time against the FMAP of the image being built. When just a part of the flash
is updated, the FMAP in flash can still describe an older layout in which the region is smaller than the SPD
data plus CRC, or missing. `update_spd_cache()` then erases that region on every boot without being able to
store a valid cache. It must refuse to update a region smaller than the SPD data of all DIMM slots plus the CRC (`SC_SPD_TOTAL_LEN + SC_CRC_LEN`, unless the TPM hash option is set), returning
`CB_ERR`, and leave the region untouched; updates to regions that are large enough must behave as before.

Host tests are the coreboot unit tests: `make build-unit-tests USE_SYSTEM_CMOCKA=0` builds them (the `tests/` directory and the submodules are provided and are restored by the verifier), a single one runs with `make tests/<dir>/<name>-test USE_SYSTEM_CMOCKA=0`. Do not edit the tests.
