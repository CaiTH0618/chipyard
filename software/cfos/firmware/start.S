#include "cfos.h"
#include "platform.h"

.section .text.init,"ax",@progbits
.balign 4
.globl _start
_start:
    csrw mie, zero
    csrci mstatus, 8
    csrr a0, mhartid
    li t0, CFOS_HART_LIMIT
    bgeu a0, t0, park
    li sp, CFOS_STACK_TOP
    slli t0, a0, CFOS_STACK_SHIFT
    sub sp, sp, t0
    csrw mscratch, sp
.option push
.option norelax
    la gp, __global_pointer$
.option pop
    la t0, trap_entry
    csrw mtvec, t0
    fence.i
    call cfos_main
park:
    wfi
    j park

.balign 4
trap_entry:
    csrr sp, mscratch
.option push
.option norelax
    la gp, __global_pointer$
.option pop
    csrr a0, mhartid
    csrr a1, mcause
    csrr a2, mepc
    csrr a3, mtval
    call cfos_trap
    j park

/* a0 = shim, a1 = args, a2 = experiment stack top. */
.globl cfos_invoke
cfos_invoke:
    addi sp, sp, -32
    sd s0, 0(sp)
    sd ra, 8(sp)
    sd gp, 16(sp)
    sd tp, 24(sp)
    mv s0, sp
    mv t0, a0
    mv a0, a1
    mv sp, a2
    li tp, 0
    fence iorw, iorw
    fence.i
    jalr t0
    mv sp, s0
    ld s0, 0(sp)
    ld ra, 8(sp)
    ld gp, 16(sp)
    ld tp, 24(sp)
    addi sp, sp, 32
    ret

.section .note.cfos,"a",@note
.balign 4
.word 5, 16, CFOS_RUNTIME_NOTE
.asciz "CFOS"
.balign 4
.quad CFOS_ABI_VERSION, CFOS_LAYOUT_ID

.section .note.GNU-stack,"",@progbits
