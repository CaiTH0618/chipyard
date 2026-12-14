CROSS ?= riscv64-unknown-elf-
CC = $(CROSS)gcc
PYTHON ?= python3
BUILD ?= build
PROFILE ?= profiles/vcu128.json
APP_ELF ?= $(BUILD)/experiment.elf

FDT = ../../toolchains/riscv-tools/riscv-isa-sim/fdt
FDT_SRC = $(addprefix $(FDT)/,fdt.c fdt_ro.c fdt_addresses.c)
FDT_HDR = $(wildcard $(FDT)/*.h)
PLATFORM = $(BUILD)/platform.h $(BUILD)/platform.ld

include sdk/flags.mk
CPPFLAGS += -Iinclude -I$(BUILD)
LINK = $(CFOS_LDFLAGS) -Wl,-L,$(BUILD)

.PHONY: all examples app check clean FORCE
all: $(BUILD)/cfos.elf
examples: $(addprefix $(BUILD)/,cpu-a.elf cpu-b.elf trap.elf console.elf)

# Keep one profile per build directory. Regenerate only when its contents change.
$(BUILD)/platform.h $(BUILD)/platform.ld &: platform_layout.py $(PROFILE) FORCE
	$(PYTHON) platform_layout.py $(PROFILE) $(BUILD)

$(BUILD)/cfos.elf: firmware/start.S firmware/runtime.c firmware/string.c firmware/mailbox.h firmware/linker.ld firmware/string.h firmware/stdlib.h include/cfos.h $(FDT_SRC) $(FDT_HDR) $(PLATFORM) Makefile sdk/flags.mk
	$(CC) $(CPPFLAGS) $(CFOS_CFLAGS) -Wno-sign-compare -Ifirmware -isystem $(FDT) $(LINK) -T firmware/linker.ld \
		firmware/start.S firmware/runtime.c firmware/string.c $(FDT_SRC) -o $@

$(BUILD)/cpu-a.elf: APP_FLAGS = -DSIGNATURE=0xaaaaaaaa
$(BUILD)/cpu-b.elf: APP_FLAGS = -DSIGNATURE=0xbbbbbbbb
$(BUILD)/cpu-a.elf $(BUILD)/cpu-b.elf: examples/cpu.c
$(BUILD)/trap.elf: examples/trap.c
$(BUILD)/cpu-a.elf $(BUILD)/cpu-b.elf $(BUILD)/trap.elf: sdk/entry.S sdk/linker.ld include/cfos.h $(PLATFORM) sdk/flags.mk Makefile
	$(CC) $(CPPFLAGS) $(CFOS_CFLAGS) $(APP_FLAGS) $(LINK) -T sdk/linker.ld sdk/entry.S $(filter %.c,$^) -o $@

$(BUILD)/console.elf: examples/console.c sdk/syscall.S sdk/entry.S sdk/linker.ld include/cfos.h $(PLATFORM) sdk/flags.mk Makefile
	$(CC) $(CPPFLAGS) $(CFOS_CFLAGS) $(LINK) -T sdk/linker.ld \
		sdk/entry.S sdk/syscall.S examples/console.c -o $@

app: $(PLATFORM)
	@test -n "$(strip $(APP_SRCS))" || { echo "Set APP_SRCS to the experiment sources" >&2; exit 1; }
	$(CC) $(CPPFLAGS) $(CFOS_CFLAGS) $(APP_FLAGS) $(LINK) -T sdk/linker.ld \
		sdk/entry.S sdk/syscall.S $(APP_SRCS) $(APP_LIBS) -o $(APP_ELF)

check: all examples
	CFOS_TEST_BUILD="$(abspath $(BUILD))" CFOS_TEST_PROFILE="$(abspath $(PROFILE))" $(PYTHON) -m unittest discover -s tests -v

clean:
	rm -f -- $(addprefix $(BUILD)/,cfos.elf cpu-a.elf cpu-b.elf trap.elf console.elf platform.h platform.ld)
