The repository in `/app` is U-Boot. `lib/lmb.c` implements the logical memory blocks allocator used for
`lmb_alloc_*` and `lmb_alloc_base`-style calls with a maximum address.

When an allocation has a maximum address (for example `lmb_alloc_mem()` with `LMB_MEM_ALLOC_MAX`) and the part of
a memory region below that address is smaller than the request, computing the candidate base underflows and memory
outside RAM can be reserved. Such a region must be skipped. If no region can satisfy the request the call must
return a negative error, leave the caller's address variable unchanged and reserve nothing; requests that fit
must give the same results as before.

Host tests are U-Boot unit tests on the sandbox build: `make sandbox_defconfig && make -j8`, then `./u-boot -T -c "ut <suite> [<test>]"`. The `test/` directory is provided and is restored by the verifier. Do not edit the tests.
