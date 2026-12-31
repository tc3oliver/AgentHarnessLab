The repository in `/app` is U-Boot. `cmd/binop.c` implements `binop op count src1 src2 [dest]`, which computes
`xor`, `or` or `and` over `count` bytes. Each source is either `*addr` (memory), the name of an environment
variable holding a hex string, or a literal hex string; the result goes to `dest` (`*addr` or an env var) or, if
`dest` is omitted, to the console.

The command trusts its arguments. A hex string longer than `count` bytes overruns the heap buffer and corrupts
memory, bad input is accepted silently, and a failed command still reports success. The sandbox builds do not
enable the command, so it is never built or tested in CI.

Make it behave as follows, without changing what valid invocations compute:

- `count` must be a non-zero decimal number, `op` must be `xor`, `or` or `and`; otherwise print the command's
  usage and fail (the command returns 1).
- A hex string (literal, or the value of an env var) must have an even number of digits, only hex digits and at
  most `count` bytes; shorter strings are zero-padded as now. Otherwise print one line and fail:
  - for a literal or an unknown name: `Error: '<arg>' is not an env var or hex string of up to <count> bytes`
  - for an env var that exists: `Error: env var '<name>' value '<value>' is not a hex string of up to <count> bytes`
- An invalid `*addr` for a source or the destination prints `Error: invalid address '<addr>'` (without the `*`) and
  fails.
- On any failure nothing is stored: the destination env var or memory keeps its previous content.
- Console output prints each result byte as `%02x ` (two hex digits and a space), 16 bytes per line, and ends on
  the last byte: when `count` is a multiple of 16 there must be no extra blank line after the data.
- Enable the `binop` command in `sandbox_defconfig` so that the sandbox build includes it (and in `sandbox64_defconfig`; that one is not covered by the tests and is not graded).

Host tests are U-Boot unit tests on the sandbox build: `make sandbox_defconfig && make -j8`, then
`./u-boot -T -c "ut cmd"`. The `test/` directory is provided and is restored by the verifier. Do not edit the tests.
