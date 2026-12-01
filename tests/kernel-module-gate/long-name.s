# Case for test_gate_cases.py in this directory: a code target whose name is longer than 256
# characters. readelf -SW and -rW print such names truncated to 256 characters, objdump prints
# the full name, so the checker must resolve the truncated name back to it; otherwise a valid
# endbr64 entry is refused as unresolvable. This is the shape rustc produces for one-section-per-
# function codegen, so the real object hits it (11 sections with names over 256 characters).
.section .text._RINvXs9_NtNtNtCshlK23TFNqsU_4core4iter8adapters4fuseINtB6_4FuseINtNtNtBc_5slice4iter4IterINtNtBc_6option6OptionNtNtNtCsgpg0phS4SCA_10nv_rs_core5rmapi3gpu12P2pLinkEntryEEEINtB6_8FuseImplBZ_E8try_folduNCINvNtNtNtBc_3ops12control_flow11ControlFlowuENCINvNvNtNtNtBa_6traits8iterator8Iterator3any5checkRB1L_NCNvMs7_B1N_INtB1N_5BoundKj0_B60_,"ax"
.Lentry:
	endbr64
	ret
.section .rodata,"a"
.quad	.Lentry+0
