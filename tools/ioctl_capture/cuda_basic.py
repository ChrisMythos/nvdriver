#!/usr/bin/env python3
"""Minimal CUDA driver-API workload: init, context, alloc, H2D, D2H, free, destroy.

Run under tools/ioctl_capture/capture_stock.sh so the ioctl sequence is recorded.
"""
import ctypes
import sys

cuda = ctypes.CDLL("libcuda.so.1")


def ok(name, rc):
    print(f"{name}: {rc}", flush=True)
    if rc != 0 and name != "cuCtxDestroy_v2":
        sys.exit(f"{name} failed with {rc}")


ok("cuInit", cuda.cuInit(0))
dev = ctypes.c_int()
ok("cuDeviceGet", cuda.cuDeviceGet(ctypes.byref(dev), 0))
ctx = ctypes.c_void_p()
ok("cuCtxCreate_v2", cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev))
ptr = ctypes.c_uint64()
ok("cuMemAlloc_v2", cuda.cuMemAlloc_v2(ctypes.byref(ptr), 1 << 20))
src = (ctypes.c_ubyte * 4096)(*[i & 0xFF for i in range(4096)])
dst = (ctypes.c_ubyte * 4096)()
ok("cuMemcpyHtoD_v2", cuda.cuMemcpyHtoD_v2(ptr, src, 4096))
ok("cuMemcpyDtoH_v2", cuda.cuMemcpyDtoH_v2(dst, ptr, 4096))
ok("cuCtxSynchronize", cuda.cuCtxSynchronize())
print("roundtrip_match", bytes(src) == bytes(dst), flush=True)
ok("cuMemFree_v2", cuda.cuMemFree_v2(ptr))
ok("cuCtxDestroy_v2", cuda.cuCtxDestroy_v2(ctx))
