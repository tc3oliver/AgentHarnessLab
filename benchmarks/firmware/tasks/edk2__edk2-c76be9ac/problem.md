The repository in `/app` is EDK II (TianoCore UEFI firmware). `NetworkPkg/IScsiDxe` extracts the iSCSI root
path (`iscsi:<servername>:<protocol>:<port>:<lun>:<targetname>`) from the DHCPv6 boot file option in
`IScsiDhcp6ExtractRootPath()`.

The parser is not robust against malformed option data. The cursor and the field lengths use a type that is
too narrow, so a long server name wraps around, and the loops that look for the field delimiters can run
past the end of the option when a delimiter is missing, or when the address terminator is not followed by the
field separator. Such root paths must be rejected with `EFI_INVALID_PARAMETER`, never loop on or read beyond
the option data, while a well-formed root path (including a DNS server name) must keep parsing to the same
configuration as before.

Fix the driver code (not the tests). The tests link `IScsiDhcp6.c` with only three small stubs, so do not introduce new external symbols. Host tests are GoogleTest binaries built with the EDK II build system:
run `make -C BaseTools`, then `source edksetup.sh` and
`build -p NetworkPkg/Test/NetworkPkgHostTest.dsc -a X64 -t GCC -b NOOPT`; the test executables are written
under `Build/NetworkPkg/HostTest/NOOPT_GCC/X64/`. Submodules needed for the build are already present. Do not
edit existing tests to make them pass.
