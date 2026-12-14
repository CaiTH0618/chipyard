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
    addi t0, sp, -16
    sd zero, 0(t0)
    csrw mscratch, t0
    addi sp, sp, -1024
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
    csrrw sp, mscratch, sp
    addi sp, sp, -160
    sd ra, 0(sp)
    sd gp, 8(sp)
    sd tp, 16(sp)
    sd t0, 24(sp)
    sd t1, 32(sp)
    sd t2, 40(sp)
    sd t3, 48(sp)
    sd t4, 56(sp)
    sd t5, 64(sp)
    sd t6, 72(sp)
    sd a0, 80(sp)
    sd a1, 88(sp)
    sd a2, 96(sp)
    sd a3, 104(sp)
    sd a4, 112(sp)
    sd a5, 120(sp)
    sd a6, 128(sp)
    sd a7, 136(sp)
    csrr t0, mscratch
    sd t0, 144(sp)
    addi t0, sp, 160
    csrw mscratch, t0
.option push
.option norelax
    la gp, __global_pointer$
.option pop
    li tp, 0
    csrr a0, mhartid
    csrr a1, mcause
    csrr a2, mepc
    csrr a3, mtval
    li t0, 11
    bne a1, t0, fatal_trap
    ld t0, 160(sp)
    beqz t0, fatal_trap
    addi a1, sp, 80
    call cfos_syscall
    bnez a0, syscall_exit
    csrr t0, mepc
    addi t0, t0, 4
    csrw mepc, t0
    ld t0, 144(sp)
    csrw mscratch, t0
    ld ra, 0(sp)
    ld gp, 8(sp)
    ld tp, 16(sp)
    ld t0, 24(sp)
    ld t1, 32(sp)
    ld t2, 40(sp)
    ld t3, 48(sp)
    ld t4, 56(sp)
    ld t5, 64(sp)
    ld t6, 72(sp)
    ld a0, 80(sp)
    ld a1, 88(sp)
    ld a2, 96(sp)
    ld a3, 104(sp)
    ld a4, 112(sp)
    ld a5, 120(sp)
    ld a6, 128(sp)
    ld a7, 136(sp)
    addi sp, sp, 160
    csrrw sp, mscratch, sp
    mret
fatal_trap:
    call cfos_trap
    j park
syscall_exit:
    ld a0, 80(sp)
    ld sp, 160(sp)
    j invoke_return

/* a0 = shim, a1 = args, a2 = experiment stack top. */
.globl cfos_invoke
cfos_invoke:
    addi sp, sp, -128
    sd s0, 0(sp)
    sd s1, 8(sp)
    sd s2, 16(sp)
    sd s3, 24(sp)
    sd s4, 32(sp)
    sd s5, 40(sp)
    sd s6, 48(sp)
    sd s7, 56(sp)
    sd s8, 64(sp)
    sd s9, 72(sp)
    sd s10, 80(sp)
    sd s11, 88(sp)
    sd ra, 96(sp)
    sd gp, 104(sp)
    sd tp, 112(sp)
    csrr t0, mscratch
    sd sp, 0(t0)
    mv s0, sp
    mv t0, a0
    mv a0, a1
    mv sp, a2
    li tp, 0
    fence iorw, iorw
    fence.i
    jalr t0
    mv sp, s0
invoke_return:
    csrr t0, mscratch
    sd zero, 0(t0)
    ld s0, 0(sp)
    ld s1, 8(sp)
    ld s2, 16(sp)
    ld s3, 24(sp)
    ld s4, 32(sp)
    ld s5, 40(sp)
    ld s6, 48(sp)
    ld s7, 56(sp)
    ld s8, 64(sp)
    ld s9, 72(sp)
    ld s10, 80(sp)
    ld s11, 88(sp)
    ld ra, 96(sp)
    ld gp, 104(sp)
    ld tp, 112(sp)
    addi sp, sp, 128
    ret

.section .note.cfos,"a",@note
.balign 4
.word 5, 16, CFOS_RUNTIME_NOTE
.asciz "CFOS"
.balign 4
.quad CFOS_ABI_VERSION, CFOS_LAYOUT_ID

.section .note.GNU-stack,"",@progbits
