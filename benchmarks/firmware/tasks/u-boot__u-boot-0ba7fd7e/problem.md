The repository in `/app` is U-Boot. The virtio drivers under `drivers/virtio/` (uclass in `virtio-uclass.c`,
transports `virtio_mmio.c`, `virtio_pci_legacy.c`, `virtio_pci_modern.c`, sandbox transport, and the NET, BLK, RNG
and 9p drivers) leak virtqueues when a virtio device is removed.

The NET, BLK and RNG drivers remove their device through `virtio_reset()`. Only the modern PCI transport frees the
device's virtqueues during reset, so after a device is removed and probed again the other transports still hold the
queues of the previous instance, and checking the device status alone does not show it.

Required behaviour (the tests exercise the sandbox transport):

- `virtio_reset()` resets the device, waits until reading the device status returns 0, and then frees all of the
  device's virtqueues. A transport's own reset operation only resets the hardware.
- When a virtio child device is removed (normal removal, or removal of its bus for DMA shutdown) its queues are
  released and its status reads 0. Probing it again creates exactly one queue (no queues accumulate from earlier
  instances), and removing it again leaves none; the bus's list of queues (`vqs` in the uclass private data) shows
  this.

Also part of the same series, not covered by the tests here: the same must hold for the MMIO and the legacy and
modern PCI transports (today only the modern PCI one frees its queues on reset); their `del_vq` operations must
take the transport's private data from the parent (transport) device, not from the functional child device the
virtqueue points to; the 9p driver must reset the device before releasing its queues; the BLK driver must validate
the device configuration before it creates its virtqueue.

Host tests are U-Boot unit tests on the sandbox build: `make sandbox_defconfig && make -j8`, then
`./u-boot -T -c "ut dm"`. The `test/` directory is provided and is restored by the verifier. Do not edit the tests.
