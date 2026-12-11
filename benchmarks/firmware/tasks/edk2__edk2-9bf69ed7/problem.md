The repository in `/app` is EDK II (TianoCore UEFI firmware). `NetworkPkg/Dhcp6Dxe` parses DHCPv6 replies
received from the network. For IA_NA and IA_TA options, `Dhcp6SeekInnerOptionSafe()` derives the length of
the options nested inside the identity association from the option-length field of the received packet.

A reply can declare an inner length larger than the bytes that are actually left in the packet. The parser
then trusts that length and walks past the end of the packet buffer. Malformed input like this must be
rejected with an error instead, for both IA_NA and IA_TA, including when the declared length is only one
byte too large, while a declared length that exactly fits the buffer must keep being accepted.

Fix the driver code (not the tests) so that over-declared lengths are rejected and every existing behaviour is
kept. Rejected input must return `EFI_DEVICE_ERROR`. The header `Dhcp6Impl.h` also defines `DHCP6_MIN_SIZE_OF_IA_NA` as an unparenthesised sum, so it gives the wrong result when used inside a larger expression such as `X - DHCP6_MIN_SIZE_OF_IA_NA`; the tests use it that way, so make the definition safe. Host tests are GoogleTest binaries built with the EDK II build system: run `make -C BaseTools`, then
`source edksetup.sh` and `build -p NetworkPkg/Test/NetworkPkgHostTest.dsc -a X64 -t GCC -b NOOPT`; the test
executables are written under `Build/NetworkPkg/HostTest/NOOPT_GCC/X64/`. Submodules needed for the build are
already present. Do not edit existing tests to make them pass.
