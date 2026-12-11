The repository in `/app` is coreboot. `src/commonlib/bsd/string.c` implements `strnlen()`, which returns the
length of a string but not more than `maxlen`.

For a large `maxlen` (for example `SIZE_MAX`) the function computes an end pointer that overflows, and then
returns 0 for a non-empty string. It must return the real length for any `maxlen`, including `SIZE_MAX`,
and keep its behaviour for all other inputs. Keep the implementation simple.

Host tests are the coreboot unit tests: `make build-unit-tests USE_SYSTEM_CMOCKA=0` builds them (the `tests/` directory and the submodules are provided and are restored by the verifier), a single one runs with `make tests/<dir>/<name>-test USE_SYSTEM_CMOCKA=0`. Do not edit the tests.
