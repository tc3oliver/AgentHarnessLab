The repository in `/app` is EDK II (TianoCore UEFI firmware). `UefiCpuPkg/Library/MmSaveStateLib` provides
SMM/MM save-state register access. On AMD platforms that require a supervisor call to read the save state,
`MmSaveStateReadRegisterByIndex()` in `AmdMmSaveState.c` reads a register through that call.

Several registers are only 2 bytes wide (segment selectors, GDT/IDT limits, LDTR and TR selectors), and the
caller's buffer is sized for the register width. The supervisor-call path stores its result as a whole 32-bit
word, so reading such a register writes past the end of the caller's buffer; the same happens for the upper
half of a register whose width is not a multiple of 4. The read must write exactly `Width` bytes into the
buffer on the supervisor-call path, as the direct-access path already does, and return the same values as
before.

Fix the library code in `UefiCpuPkg/Library/MmSaveStateLib/AmdMmSaveState.c`. The unit test compiles that file on its own, with stubs only for `NeedSysCall()` and `SysCall()`, so keep the fix inside that file and call only functions it already uses. The test sources are supplied by the verifier and are not in the repository at this commit.
Do not edit the tests. Host tests are built with the EDK II build system: run
`make -C BaseTools/Source/C EXTRA_OPTFLAGS=-Wno-error CC="gcc -std=gnu17"`, then `source edksetup.sh` and
`build -p UefiCpuPkg/Test/UefiCpuPkgHostTest.dsc -a X64 -t GCC -b NOOPT` (if a warning of the newer compiler stops the build in code you did not
touch, remove ` -Werror` from `Conf/tools_def.txt`); the executables are written under
`Build/UefiCpuPkg/HostTest/NOOPT_GCC/X64/` and are built with AddressSanitizer. Submodules needed for the build are
already present.
