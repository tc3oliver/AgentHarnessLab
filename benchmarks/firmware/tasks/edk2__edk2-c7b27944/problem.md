The repository in `/app` is EDK II (TianoCore UEFI firmware). `SecurityPkg/Library/DxeTpm2MeasureBootLib`
measures every loaded PE/COFF image into the TPM event log. For each image it builds an `EFI_TCG2_EVENT` whose
size is computed in `DxeTpm2MeasureBootLib.c` from the size of the image's file path, using unchecked 32-bit
arithmetic. A very large file path makes that size wrap around, so the event buffer is allocated too small
and then written past its end.

The library already keeps its input checks in `DxeTpm2MeasureBootLibSanitization.c/.h` (for example
`SanitizePrimaryHeaderGptEventSize()`). Add the equivalent check for the image-load event there, with this
contract, and use it from the measurement code:

    EFI_STATUS SanitizePeImageEventSize (IN UINT32 FilePathSize, OUT UINT32 *EventSize);

On success `*EventSize` is the total size of the `EFI_TCG2_EVENT` for an image-load event with a file path of
`FilePathSize` bytes: the offset of `DevicePath` inside `EFI_IMAGE_LOAD_EVENT` plus `FilePathSize`, plus the
offset of `Event` inside `EFI_TCG2_EVENT`. If either addition overflows 32 bits, return `EFI_BAD_BUFFER_SIZE`.
When the helper fails, the measurement must return `EFI_UNSUPPORTED` and must not allocate.

Do not edit the tests. Host tests are built with the EDK II build system: run
`make -C BaseTools/Source/C EXTRA_OPTFLAGS=-Wno-error CC="gcc -std=gnu17"`, then `source edksetup.sh` and
`build -p SecurityPkg/Test/SecurityPkgHostTest.dsc -a X64 -t GCC -b NOOPT`; the executables are written under
`Build/SecurityPkg/HostTest/NOOPT_GCC/X64/`. Submodules needed for the build are already present.
