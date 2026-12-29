"""Shared C macro stubs for standalone tests/vm NVKMS host fixtures."""

ZERO_EDID_SYNC_LIMITS_STUB = (
    "#define nv_rs_nvkms_edid_sync_limits(buf, len, out) "
    "((void)(buf), (void)(len), memset((out), 0, 16), (u8)0)"
)
