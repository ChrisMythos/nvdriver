# Case for test_gate_cases.py in this directory: a data relocation to a code entry that is not an
# endbr64 pad, with no entry evidence anywhere in the object. Under enforced IBT the target is recorded
# and refused; with IBT not in effect the check reports green over the same target, so the case shows
# that a green check there means the rule was skipped, not that the target was an entry pad.
.section .text,"ax"
entry:
	ret
.section .rodata,"a"
.quad	entry
