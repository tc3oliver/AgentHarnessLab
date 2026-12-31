The repository in `/app` is U-Boot. `drivers/mtd/ubi/io.c` reads and validates the volume identifier (VID)
header of a physical eraseblock.

The `data_size` field of the VID header is not validated against the eraseblock geometry. A header whose
`data_size` is larger than the LEB size must be treated as a bad header (logged as an error) so that attaching
the device fails with `-EINVAL`; a header with `data_size` equal to the LEB size, as written by a full static
volume, must remain valid.

Host tests are U-Boot unit tests on the sandbox build: `make sandbox_defconfig && make -j8`, then `./u-boot -T -c "ut <suite> [<test>]"`. The `test/` directory is provided and is restored by the verifier. Do not edit the tests.
