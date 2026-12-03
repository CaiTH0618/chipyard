OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY { HBM (rwx) : ORIGIN = 0x80000000, LENGTH = 256M }
PHDRS { code PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }

SECTIONS {
  .text : { KEEP(*(.text.init)) *(.text .text.*) } > HBM :code
  .rodata : { KEEP(*(.rodata.abi)) *(.rodata .rodata.* .srodata .srodata.*) } > HBM :code
  .data : ALIGN(64) { *(.data .data.* .sdata .sdata.*) } > HBM :data
  PROVIDE(__global_pointer$ = ADDR(.data) + 0x800);
  .bss (NOLOAD) : ALIGN(16) {
    __bss_start = .;
    *(.bss .bss.* .sbss .sbss.*) *(COMMON)
    . = ALIGN(16); __bss_end = .;
  } > HBM :data
  __stack_top = ORIGIN(HBM) + 0x10000;
  __image_limit = __stack_top - 2 * 0x4000;
  __mailboxes = ORIGIN(HBM) + 0x30000;
  __sync = __mailboxes + 0x100;
  __input = ORIGIN(HBM) + 0x50000;
  __outputs = ORIGIN(HBM) + 0x51000;
  ASSERT(__bss_end <= __image_limit, "firmware overlaps hart stacks")
  ASSERT(__stack_top <= __mailboxes && __mailboxes + 256 <= __sync, "mailbox overlap")
  ASSERT(__sync + 64 <= __input && __input + 512 <= __outputs, "test buffer overlap")
  ASSERT(__outputs + 1280 <= ORIGIN(HBM) + LENGTH(HBM), "outputs outside HBM")
  /DISCARD/ : { *(.comment) *(.eh_frame*) *(.note*) }
}
