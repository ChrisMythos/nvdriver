SECTIONS {
  .text.dupname : { *(.text.a) }
  .text.dupname : { *(.text.b) }
  .rodata : { *(.rodata) }
}
