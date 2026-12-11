The repository in `/app` is EDK II (TianoCore UEFI firmware). `FmpDevicePkg/Library/FmpDependencyLib` evaluates
the dependency expression (depex) that comes with a firmware capsule payload (`EvaluateDependency()`).

Add support for the `EFI_FMP_DEP_DECLARE_LENGTH` opcode (UEFI 2.10, table 23.4). It is followed by a 32-bit
little-endian length and declares the total size in bytes of the dependency expression, including the opcode
itself, so a malformed expression can be rejected without parsing the other opcodes. Evaluating it must:

- fail if the 32-bit length does not fit before the end of the expression, with the new last-attempt status
  `LAST_ATTEMPT_STATUS_DEPENDENCY_LIB_ERROR_DECLARE_LENGTH_BEYOND_DEPEX`;
- fail if the opcode is not the first one of the expression, with
  `LAST_ATTEMPT_STATUS_DEPENDENCY_LIB_ERROR_DECLARE_LENGTH_NOT_FIRST_OPCODE`;
- fail if the declared length differs from the size of the expression, with
  `LAST_ATTEMPT_STATUS_DEPENDENCY_LIB_ERROR_DECLARE_LENGTH_INCORRECT`;
- otherwise push the declared length on the stack and continue after the 4 length bytes.

The new status values go into `FmpDevicePkg/PrivateInclude/FmpLastAttemptStatus.h` (add them to the existing
dependency-library group). The code that computes the offset of the depex payload inside a capsule must skip
this opcode and its 4 length bytes as well. Existing expressions must evaluate exactly as before.

Do not edit the tests. Host tests are built with the EDK II build system: run
`make -C BaseTools/Source/C EXTRA_OPTFLAGS=-Wno-error CC="gcc -std=gnu17"`, then `source edksetup.sh` and
`build -p FmpDevicePkg/Test/FmpDeviceHostPkgTest.dsc -a X64 -t GCC -b NOOPT` (if a warning of the newer compiler stops the build in code you did not
touch, remove ` -Werror` from `Conf/tools_def.txt`); the executables are written under
`Build/FmpDevicePkg/HostTest/NOOPT_GCC/X64/` and are built with AddressSanitizer. Submodules needed for the build are
already present.
