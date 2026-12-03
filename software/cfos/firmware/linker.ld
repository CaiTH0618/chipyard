OUTPUT_ARCH(riscv)
ENTRY(_start)
INCLUDE platform.ld
PHDRS { text PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); note PT_NOTE FLAGS(4); }
SECTIONS {
    . = CFOS_RESIDENT_BASE;
    .text : { KEEP(*(.text.init)) *(.text .text.*) } :text
    .rodata : { *(.rodata .rodata.* .srodata*) } :text
    .note.cfos : ALIGN(4) { KEEP(*(.note.cfos)) } :text :note
    .data : ALIGN(64) { *(.data .data.* .sdata*) } :data
    PROVIDE(__global_pointer$ = ADDR(.data) + 0x800);
    .bss (NOLOAD) : ALIGN(16) { *(.bss .bss.* .sbss*) *(COMMON) } :data
    ASSERT(. <= CFOS_MAILBOX_ADDR, "CFOS image overlaps its mailbox")
    /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note.GNU-stack) }
}
