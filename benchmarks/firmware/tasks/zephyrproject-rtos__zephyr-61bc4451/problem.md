The repository in `/app` is the Zephyr RTOS. `kernel/work.c` implements work queues; `k_work_queue_start()` accepts a configuration with `.essential = true`, which marks the queue thread as essential (the system must not run without it), and `k_work_queue_stop()` stops a queue.

Stopping an essential work queue today takes down an essential thread. `k_work_queue_stop()` must refuse for such a queue: it returns `-ENOTSUP`, the queue keeps running and keeps accepting and running work. Queues that are not essential stop as before. Document the new return value in `include/zephyr/kernel.h`.

Tests run with twister on the `native_sim` board: `ZEPHYR_BASE=/app python3 scripts/twister -T <test dir> -p native_sim`. The `tests/` directory is provided and is restored by the verifier. Do not edit the tests, `scripts/` or the ztest framework.
