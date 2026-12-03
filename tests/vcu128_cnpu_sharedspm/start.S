.section .text.init,"ax",@progbits
.balign 4
.globl _start
_start:
    csrw mie, zero
    csrci mstatus, 8
    csrr a0, mhartid
    li t0, 2
    bgeu a0, t0, park
.option push
.option norelax
    la gp, __global_pointer$
.option pop
    la sp, __stack_top
    slli t0, a0, 14
    sub sp, sp, t0
    la t0, trap_entry
    csrw mtvec, t0
    bnez a0, enter_c
    la t0, __bss_start
    la t1, __bss_end
clear_bss:
    bgeu t0, t1, enter_c
    sd zero, 0(t0)
    addi t0, t0, 8
    j clear_bss
enter_c:
    fence.i
    call rocket_main
park:
    wfi
    j park

.balign 4
trap_entry:
    csrr a0, mhartid
    csrr a1, mcause
    csrr a2, mepc
    csrr a3, mtval
    la sp, __stack_top
    slli t0, a0, 14
    sub sp, sp, t0
    call rocket_trap
    j park
