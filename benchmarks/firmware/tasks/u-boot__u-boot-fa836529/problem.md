The repository in `/app` is U-Boot. `drivers/mtd/ubi/vtbl.c` validates the UBI volume table when attaching.

For a static volume the size of the data in its last logical eraseblock (LEB) is not validated. Reject a static
volume whose last-LEB data size is negative or larger than the volume's usable LEB size (the LEB size minus the
volume's data padding, which is smaller than the LEB size when the volume has padding), so that attaching the
device fails with `-EINVAL`. A static volume whose data exactly fills the usable LEB size, with or without data
padding, must still attach and read back correctly.

Host tests are U-Boot unit tests on the sandbox build: `make sandbox_defconfig && make -j8`, then `./u-boot -T -c "ut <suite> [<test>]"`. The `test/` directory is provided and is restored by the verifier. Do not edit the tests.
