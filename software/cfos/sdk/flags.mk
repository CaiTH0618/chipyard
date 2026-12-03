CFOS_CFLAGS = -march=rv64ima_zicsr_zifencei -mabi=lp64 -mcmodel=medany \
	-O2 -g -Wall -Wextra -Werror -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pie -fno-asynchronous-unwind-tables -msmall-data-limit=0 -mno-relax \
	-ffunction-sections -fdata-sections
CFOS_LDFLAGS = -nostdlib -static -no-pie -Wl,--build-id=none,--no-relax,--gc-sections
