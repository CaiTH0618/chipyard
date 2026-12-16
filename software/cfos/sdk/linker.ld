OUTPUT_ARCH(riscv)
ENTRY(_cfos_entry)
INCLUDE platform.ld
PHDRS { text PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); note PT_NOTE FLAGS(4); weights PT_LOAD FLAGS(4); }
SECTIONS {
    . = CFOS_APP_BASE;
    .text : { KEEP(*(.text.init)) *(.text .text.*) } :text
    .rodata : { *(.rodata .rodata.* .srodata*) } :text
    .note.cfos : ALIGN(4) { KEEP(*(.note.cfos)) } :text :note
    .data : ALIGN(64) { *(.data .data.* .sdata*) } :data
    PROVIDE(__global_pointer$ = ADDR(.data) + 0x800);
    .bss (NOLOAD) : ALIGN(16) { *(.bss .bss.* .sbss*) *(COMMON) } :data
    .cnpu.weights : ALIGN(64) { *(.cnpu.weights) } :weights
    PROVIDE(__cfos_image_end = .);
    ASSERT(. <= CFOS_APP_END, "experiment image exceeds its memory window")
    /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note.GNU-stack) }
}
