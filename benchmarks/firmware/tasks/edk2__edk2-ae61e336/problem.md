The repository in `/app` is EDK II (TianoCore UEFI firmware). The PEI and DXE cores consume resource
descriptor HOBs (memory bins, the DXE Global Coherency Domain code, the PEI dispatcher, the capsule PEIM).

They only understand `EFI_HOB_TYPE_RESOURCE_DESCRIPTOR`. A platform can also publish
`EFI_HOB_TYPE_RESOURCE_DESCRIPTOR2`, whose layout differs (it reports `ResourceCapabilities` rather than a
`ResourceAttribute` field), and those HOBs are currently ignored or misread. For example, looking up the
resource HOB that holds the memory type information must also find a matching version-2 descriptor, and must
still fail when more than one descriptor matches.

The host tests use a strict mock of `HobLib` that expects only `GetNextResourceHob()`: walk resource HOBs through that call and add no other `HobLib` calls.

Make the core code treat both HOB types as resource descriptors, reading the attribute from the right member
for each type, and keep the behaviour for the existing HOB type unchanged. Do not edit the tests. Host tests
are GoogleTest binaries built with the EDK II build system: run `make -C BaseTools`, then
`source edksetup.sh` and `build -p MdeModulePkg/Test/MdeModulePkgHostTest.dsc -a X64 -t GCC -b NOOPT`; the
executables are written under `Build/MdeModulePkg/HostTest/NOOPT_GCC/X64/`. Submodules needed for the build
are already present.
