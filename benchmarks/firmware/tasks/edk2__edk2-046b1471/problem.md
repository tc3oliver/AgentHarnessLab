The repository in `/app` is EDK II (TianoCore UEFI firmware). `StandaloneMmPkg/Drivers/MmCommunicationDxe`
forwards a communication buffer from the non-secure world to MM. `ProcessCommunicationBuffer()` computes the
number of bytes to copy from the buffer header: for the version 1 header it adds the header offset to the
caller-supplied 64-bit `MessageLength`, and for the version 3 header it adds the header size to `MessageSize`.
These additions are not checked, so a huge length wraps around to a small value that passes the size check.
In addition, the size reported back by MM (`ReturnBufferSize`) is trusted when copying the reply out.

Make the driver reject such buffers with `EFI_INVALID_PARAMETER` when a length addition overflows, and with
`EFI_BAD_BUFFER_SIZE` when the reported return size is larger than the buffer, without changing the behaviour
for valid buffers.

Fix the driver under `StandaloneMmPkg/Drivers/MmCommunicationDxe`.
Do not edit the tests. Host tests are built with the EDK II build system: run
`make -C BaseTools/Source/C EXTRA_OPTFLAGS=-Wno-error CC="gcc -std=gnu17"`, then `source edksetup.sh` and
`build -p StandaloneMmPkg/Test/StandaloneMmPkgHostTest.dsc -a X64 -t GCC -b NOOPT` (if a warning of the newer compiler stops the build in code you did not
touch, remove ` -Werror` from `Conf/tools_def.txt`); the executables are written under
`Build/StandaloneMmPkg/HostTest/NOOPT_GCC/X64/` and are built with AddressSanitizer. Submodules needed for the build are
already present.
