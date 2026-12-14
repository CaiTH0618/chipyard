#include "cfos.h"

.section .text
.macro syscall name, number
.globl \name
.type \name, @function
\name:
    li a7, \number
    ecall
    ret
.size \name, .-\name
.endm

syscall cfos_read, CFOS_SYS_READ
syscall cfos_write, CFOS_SYS_WRITE
syscall cfos_exit, CFOS_SYS_EXIT

.section .note.GNU-stack,"",@progbits
