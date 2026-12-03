#include "cfos.h"

.section .text.init,"ax",@progbits
.balign 4
.globl _cfos_entry
_cfos_entry:
.option push
.option norelax
    la gp, __global_pointer$
.option pop
    tail cfos_entry

.section .note.cfos,"a",@note
.balign 4
.word 5, 8, CFOS_APP_NOTE
.asciz "CFOS"
.balign 4
.quad CFOS_ABI_VERSION

.section .note.GNU-stack,"",@progbits
