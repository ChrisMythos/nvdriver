# Offline testing

## Fake GSP

Host-side software model of GSP-RM with fault injection. No GPU, no module.

```sh
cd src/nvidia && RUSTUP_TOOLCHAIN=nightly-2026-11-29 cargo test --lib fake_gsp
```

Code: `src/nvidia/src/gpu/fake_gsp.rs` (model) and `fake_gsp/tests.rs` (tests), `#[cfg(test)]` only.

### What is modelled

- **R620 linked queues** (`R620LinkedQueues`): the shared DMA image in the `R620BootQueues`
  layout (63 command slots, 127 status slots, firmware-owned status header), the
  `QUEUE_HEAD`/`CMDQ_TAIL`/`QUEUE_TAIL`/`MSGQ_TAIL` registers, monotonic cursors, slot
  modulo wrap-around, multi-page elements. The model parses every command element (MCTP
  magic, NVDM type, length fields, RPC header, strictly increasing sequence) and records
  protocol violations; `assert_balanced()` checks that cursors balance and none occurred.
  It also enforces the driver's DMA access rules (reads only in the status queue, writes
  only to command slots or the SEEN magic).
- Scripted replies per request (`Fault`): ok, silent, late (released by `deliver_late()`),
  bad magic, bad sequence, wrong function, `rpc_result` codes, embedded control/alloc
  status codes (0x1f/0x56/0x57/0x51), payload of any size, truncated, `CONTINUATION_RECORD`
  split, flipped payload bit. Unsolicited events (`push_event`) and the GMCAPI `GSP_INIT`
  exchange.
- Driver-side faults: failure of the n-th DMA read/write (`NvStatus(0xffff)`, the error the
  Linux queue adapter returns), failure of a doorbell or ack register write, withheld status
  header (link timeout), tiny caller frames.
- **Legacy page ring** (`send_rpc*`, `recv_rpc*`, `wait_for_rm_init_done`): `LegacyGsp`
  validates the XOR checksum and sequence of what the driver sends and writes replies,
  including fragmented ones, into a small wrapping ring.
- `Host::rpc` exercises `R620LinkedQueues::rm_rpc`, which is the exact code path of the
  kernel's `R620PreparedDma::rm_rpc` (the kernel now calls it; no behaviour change).

### What is NOT modelled

- Real GSP-RM behaviour. Statuses, reply sizes and ordering are chosen by the test; they only
  exist on hardware. A passing test means the driver handles that wire behaviour, not that
  GSP-RM produces it.
- The kernel-only layer: `service_r620_rm`, `LinuxR620Queue`, DMA allocation (`-12`) at each
  allocation point, session teardown, `stop_phase`. These live in the kernel crate and cannot
  be built on the host. DMA read/write failure is injected at the `R620QueueMemory` seam
  instead.
- `u32` cursor wrap at 2^32 (needs private state), cache/coherency, timing, interrupts,
  encrypted (CC) elements, the sequencer and boot (`execute_gsp_boot`), RM-class semantics.
- The R620 element has no checksum (`unpack_message_620`), so "bad checksum" is only
  testable on the legacy ring.

### Findings pinned by tests

- A reply element whose header (length) fails validation is never consumed; the queues then
  refuse every later RPC with `NV_ERR_RESET_REQUIRED` before publishing it, until a new session
  links them (`corrupt_magic_blocks_further_rpcs_until_the_queues_are_relinked`). A malformed
  message in an element of valid length is consumed and reported, and the next RPC works. An
  element larger than the caller's frame is left in place.
- After a timeout the driver does not wedge: a late reply is dispatched as an unrelated
  message by sequence mismatch and the next RPC works.
- `wait_rm_reply` returns only the primary packet of a `CONTINUATION_RECORD` reply.
- Largest accepted reply payload is `RPC_MAX_LENGTH - 0x20` (65456 bytes), not the 16-page
  element limit.

## Fuzz / property tests

`src/nvidia/src/rmapi/fuzz_tests.rs` (no GPU, no module, seeded xorshift, no extra dependencies):

```sh
cd src/nvidia && RUSTUP_TOOLCHAIN=nightly-2026-11-29 cargo test --lib fuzz_
NV_RS_FUZZ_ITERS=30 ...   # random payloads per case (default 2); scales the codec rounds too
```

- **Control sweep**: every exported method of `control_table::METHODS` (plus unknown, null and
  deprecated-converter commands) goes through `ControlNode::prepare` + `execute` as
  `NV_ESC_RM_CONTROL`, on a client, device, subdevice and BinaryApi object of a modelled GV100.
  Sizes: declared, 0, declared±1, `MAX_PARAMS+1`; payloads zero / 0xff / random; random flags.
  Asserts: no panic, status defined (`< 0x80`, a `NV_WARN_*` in `0x1xxxx`, or `0xffff`),
  copy plan `<= MAX_PARAMS`, and an identical transcript hash for the same seed.
- Other tests: `execute` with a block of the wrong length is refused, repeated calls do not
  regain OK after a refusal, oversized plans are capped.
- **Codec properties**: PTE encode/decode round trip and canonical decode (all architectures
  and page sizes), PDE/leaf-plan never panic, GSP message pack/unpack round trip plus
  single-bit corruption detection, RM control/alloc header round trips, and random-byte
  decoders (CrashCat, HS binary params, NVKV / R620 static info).
