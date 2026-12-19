.section .boot, "ax"
.global _start
_start:
    csrr a0, mhartid
    bnez a0, 1f
    li sp, 0x202000000
    li t0, 0x201000000
    jr t0
1:
    wfi
    j 1b

.section .text.entry, "ax"
    call run_attention
1:
    wfi
    j 1b
