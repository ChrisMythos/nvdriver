# Case for test_gate_cases.py in this directory: two distinct sections that share one name. GNU as
# cannot make this - it merges sections with the same name and warns "ignoring changed section
# attributes" - so the case is assembled and then linked with ld -r and the linker script beside it,
# which keeps two output sections under the same name. The first has an endbr64 entry, the second is
# empty. With last-wins name lookup objdump's single header for the shared name is attributed to the
# last index, so the endbr64 is recorded under the empty section and the .quad to it passes both
# relocation checks. The name cannot be attributed, so it is recorded as a duplicate and its targets
# are refused.
.section ".text.a","ax"
.La:
	endbr64
	ret
.section ".text.b","ax"
.section .rodata,"a"
.quad	.text.b
