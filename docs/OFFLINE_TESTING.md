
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
