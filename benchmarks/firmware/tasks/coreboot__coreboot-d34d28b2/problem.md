The repository in `/app` is coreboot. `src/drivers/efi/efivars.c` reads and writes EFI variables in a
firmware-volume variable store held in a flash region (the SMMSTORE option backend).

Every lookup of a variable (get, print) walks the records and, after the last record, also checks that the whole
unused remainder of the store is erased, reading it byte by byte. The unused space is normally most of the store,
so each lookup reads almost all of it, which takes seconds when the flash is not cached.

A lookup only needs to know that no partially written record follows the last one. Make lookups check only the
space where the next record header would start, and keep requiring the whole unused space to be erased before a
write modifies the store: a store with a stray non-erased byte beyond the next header must still be readable, and
writing to it must still fail with `CB_EFI_VS_CORRUPTED_INVALID`. Behaviour for every valid or corrupt store
that is already handled must not change.

Host tests are the coreboot unit tests: `make build-unit-tests USE_SYSTEM_CMOCKA=0` builds them (the `tests/` directory and the submodules are provided and are restored by the verifier), a single one runs with `make tests/<dir>/<name>-test USE_SYSTEM_CMOCKA=0`. Do not edit the tests.
