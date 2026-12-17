The repository in `/app` is EDK II (TianoCore UEFI firmware). `NetworkPkg/Ip6Dxe` is the IPv6 network driver.
It validates IPv6 extension header chains with `Ip6IsExtsValid()` (in `Ip6Option.c`), and that function is
given the packet bytes it may look at.

The validation reads extension headers without first checking that the fixed header fields and the
advertised header length fit inside the data it was given. Truncated headers, headers whose declared length
runs past the supplied data, and a header that sits exactly at the end of the data can therefore be read
out of bounds. These inputs must be rejected (the function returns FALSE) for the Hop-by-Hop, Destination,
Routing, Fragment and Authentication headers, while valid chains, and a zero-length payload that keeps the
caller's protocol, must keep working.

Fix the driver code under `NetworkPkg/Ip6Dxe` (not the tests). Host tests are GoogleTest binaries built with
the EDK II build system: run `make -C BaseTools`, then `source edksetup.sh` and
`build -p NetworkPkg/Test/NetworkPkgHostTest.dsc -a X64 -t GCC -b NOOPT`; the test executables are written
under `Build/NetworkPkg/HostTest/NOOPT_GCC/X64/` and are built with AddressSanitizer. Submodules needed for
the build are already present. Do not edit existing tests to make them pass.
