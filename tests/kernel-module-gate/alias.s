# Case for test_gate_cases.py in this directory: objdump shows only one symbol per address, so the
# second name at the entry is not in objdump's output at all. Resolved by name the relocation is
# dropped and never recorded, so the ENDBR rule passes over an empty set. Resolved through the ELF
# symbol table both targets are recorded: the alias at the entry is an endbr64 entry pad, and the
# alias inside the multi-byte instruction is recorded as a target that is not an entry pad.
.section .text,"ax"
.globl symAliasA
symAliasA:
	endbr64
	mov	$0x12345678,%eax		# 5 bytes at 4
.globl symAliasB
.equ symAliasB, symAliasA		# same address, second name, absent from objdump output
.globl symAliasC
.equ symAliasC, symAliasA+5		# inside the mov, not a real instruction boundary
.section .rodata,"a"
.quad	symAliasB
.quad	symAliasC
