CROSS ?= riscv64-unknown-elf-
CC = $(CROSS)gcc

BUILD = build
ELF = $(BUILD)/cnpu_sharedspm_fpga.elf
CNPU_INCLUDE = ../../generators/cnpu/software/include
CPPFLAGS += -I$(CNPU_INCLUDE)
CFLAGS += -march=rv64ima_zicsr_zifencei -mabi=lp64 -mcmodel=medany \
	-O2 -g -Wall -Wextra -Werror -ffreestanding -fno-builtin -fno-stack-protector \
	-fno-pie -fno-asynchronous-unwind-tables -msmall-data-limit=0 -mno-relax
LDFLAGS += -nostdlib -static -no-pie -Wl,--build-id=none,--no-relax,-T,linker.ld,-Map,$(BUILD)/cnpu_sharedspm_fpga.map

.PHONY: all inspect
all: $(ELF)

$(ELF): start.S shared_spm_fpga.c protocol.h linker.ld $(CNPU_INCLUDE)/cnpu_mmio.h Makefile
	mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) start.S shared_spm_fpga.c -o $@

inspect: $(ELF)
	$(CROSS)readelf -h -lW -A $<
	$(CROSS)objdump -d $< > $(BUILD)/cnpu_sharedspm_fpga.dis
