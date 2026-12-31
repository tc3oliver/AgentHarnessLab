The repository in `/app` is the Zephyr RTOS. `include/zephyr/sys/spsc_lockfree.h` implements a lock-free single-producer single-consumer queue over a ring buffer whose size is a power of two.

`spsc_prev(spsc, item)` must return a pointer to the entry that precedes `item` in the queue, or NULL if `item` is the oldest entry that has not been consumed yet. It gives wrong results for queues whose element type is larger than one byte, including after the indices have wrapped around the end of the buffer over several produce/consume rounds. It must work for elements of any size, and queues of single-byte elements must keep working as before.

Tests run with twister on the `native_sim` board: `ZEPHYR_BASE=/app python3 scripts/twister -T <test dir> -p native_sim`. The `tests/` directory is provided and is restored by the verifier. Do not edit the tests, `scripts/` or the ztest framework.
