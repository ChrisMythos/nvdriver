# Control case for the same rule in test_gate_cases.py: the nine protocol names are defined in the
# symbol table, so the export set must still count them. They share one address because only their
# symbol table entries matter here.
.section .text,"ax"
.globl nv_rs_protocol_version
nv_rs_protocol_version:
	endbr64
	ret
.globl nv_rs_gpu_capabilities
.equ nv_rs_gpu_capabilities, nv_rs_protocol_version
.globl nv_rs_event_selftest
.equ nv_rs_event_selftest, nv_rs_protocol_version
.globl nv_rs_gpu_prepare_owned
.equ nv_rs_gpu_prepare_owned, nv_rs_protocol_version
.globl nv_rs_gpu_set_probe_identity
.equ nv_rs_gpu_set_probe_identity, nv_rs_protocol_version
.globl nv_rs_gpu_registry_publish
.equ nv_rs_gpu_registry_publish, nv_rs_protocol_version
.globl nv_rs_gpu_registry_retire
.equ nv_rs_gpu_registry_retire, nv_rs_protocol_version
.globl nv_rs_sysmem_prepare
.equ nv_rs_sysmem_prepare, nv_rs_protocol_version
.globl nv_rs_sysmem_close
.equ nv_rs_sysmem_close, nv_rs_protocol_version
