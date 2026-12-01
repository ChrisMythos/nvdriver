# Case for test_gate_cases.py in this directory: a data relocation whose addend lands
# inside a multi-byte instruction. It is a code target, so the gate must resolve it
# and refuse it; before the fix the checker dropped unresolvable targets and the
# ENDBR rule passed vacuously.
.section .text,"ax"
endbr64
.Lmov:
	mov	$0x12345678,%eax		# 5 bytes at 4; offset 6 is inside the instruction
.section .rodata,"a"
.quad	.Lmov+2			# readelf reports this as .text + 6
