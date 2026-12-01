# Case for test_gate_cases.py in this directory: two symbol names sharing their first 256
# characters, so the symbol path has the same identity problem as the section path. One name is
# exactly 256 characters, the other is longer, so the printed form of the longer one can be the
# shorter one's name. The relocation targets the longer symbol, which is the endbr64 entry, so the
# test knows which entity the entry really names: readelf -W prints symbol names in full (the GNU
# 256-character limit applies to names taken from the section string table, which is why
# duplicate-prefix.s is printed truncated), so this relocation resolves to the endbr64 entry; a
# readelf that truncates prints both as the same string, which is not a unique identity and must be
# refused. Resolving it to the first symbol, a ret, is the wrong answer and fails either branch.
.section .text,"ax"
.globl symAaaaaaaaaa_RINvXs9_NtNtNtCshlK23TFNqsU_4core4iter8adapters4fuseINtB6_4FuseINtNtNtBc_5slice4iter4IterINtNtBc_6option6OptionNtNtNtCsgpg0phS4SCA_10nv_rs_core5rmapi3gpu12P2pLinkEntryEEEINtB6_8FuseImplBZ_E8try_folduNCINvNtNtNtBc_3ops12control_flow11ControlFl
symAaaaaaaaaa_RINvXs9_NtNtNtCshlK23TFNqsU_4core4iter8adapters4fuseINtB6_4FuseINtNtNtBc_5slice4iter4IterINtNtBc_6option6OptionNtNtNtCsgpg0phS4SCA_10nv_rs_core5rmapi3gpu12P2pLinkEntryEEEINtB6_8FuseImplBZ_E8try_folduNCINvNtNtNtBc_3ops12control_flow11ControlFl:
	ret
.globl symAaaaaaaaaa_RINvXs9_NtNtNtCshlK23TFNqsU_4core4iter8adapters4fuseINtB6_4FuseINtNtNtBc_5slice4iter4IterINtNtBc_6option6OptionNtNtNtCsgpg0phS4SCA_10nv_rs_core5rmapi3gpu12P2pLinkEntryEEEINtB6_8FuseImplBZ_E8try_folduNCINvNtNtNtBc_3ops12control_flow11ControlFlBBBBBB
symAaaaaaaaaa_RINvXs9_NtNtNtCshlK23TFNqsU_4core4iter8adapters4fuseINtB6_4FuseINtNtNtBc_5slice4iter4IterINtNtBc_6option6OptionNtNtNtCsgpg0phS4SCA_10nv_rs_core5rmapi3gpu12P2pLinkEntryEEEINtB6_8FuseImplBZ_E8try_folduNCINvNtNtNtBc_3ops12control_flow11ControlFlBBBBBB:
	endbr64
	ret
.section .rodata,"a"
.quad	symAaaaaaaaaa_RINvXs9_NtNtNtCshlK23TFNqsU_4core4iter8adapters4fuseINtB6_4FuseINtNtNtBc_5slice4iter4IterINtNtBc_6option6OptionNtNtNtCsgpg0phS4SCA_10nv_rs_core5rmapi3gpu12P2pLinkEntryEEEINtB6_8FuseImplBZ_E8try_folduNCINvNtNtNtBc_3ops12control_flow11ControlFlBBBBBB			# readelf -W prints this in full; a truncating readelf prints the shared form
