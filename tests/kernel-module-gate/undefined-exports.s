# Case for test_gate_cases.py in this directory: the nine protocol names are referenced but not
# defined, so every symtab entry for them is undefined (st_shndx == SHN_UNDEF). The export set was
# built from every symtab entry, so protocol_exports_present passed on an object that defines nothing;
# the nm --defined-only check it replaced rejected this case, and object-only mode has no module
# undefined-symbol check to catch it. Undefined symbols stay in elf_symbols for relocation analysis.
.section .rodata,"a"
.quad	nv_rs_protocol_version
.quad	nv_rs_gpu_capabilities
.quad	nv_rs_event_selftest
.quad	nv_rs_gpu_prepare_owned
.quad	nv_rs_gpu_set_probe_identity
.quad	nv_rs_gpu_registry_publish
.quad	nv_rs_gpu_registry_retire
.quad	nv_rs_sysmem_prepare
.quad	nv_rs_sysmem_close
