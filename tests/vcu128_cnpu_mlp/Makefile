MODEL ?= mnist
SAMPLES ?= all
GROUP_TIMEOUT_CYCLES ?= $(if $(filter cifar10,$(MODEL)),100000000,20000000)
DATA_DIR ?= $(HOME)/proj/SimpleNNs/for_npu
PYTHON ?= python3
ROOT := $(abspath ../..)
CFOS := $(ROOT)/software/cfos
FDT := $(ROOT)/toolchains/riscv-tools/riscv-isa-sim/fdt
CNPU := $(ROOT)/generators/cnpu/software
OUT := $(CURDIR)/build/$(MODEL)-$(SAMPLES)

.PHONY: build
build:
	$(PYTHON) -B build_assets.py "$(DATA_DIR)/$(MODEL)_mlp" "$(SAMPLES)" "$(OUT)"
	$(MAKE) -C "$(CFOS)" app BUILD="$(OUT)/sdk" APP_ELF="$(OUT)/mlp.elf.tmp" \
	  APP_SRCS="$(CURDIR)/mlp.c $(OUT)/assets.S $(CFOS)/firmware/string.c $(FDT)/fdt.c $(FDT)/fdt_ro.c $(FDT)/fdt_addresses.c" \
	  APP_FLAGS="-DGROUP_TIMEOUT_CYCLES=$(GROUP_TIMEOUT_CYCLES) -I$(OUT) -I$(CNPU)/include -I$(CFOS)/firmware -isystem $(FDT) -Wno-sign-compare"
	mv -- "$(OUT)/mlp.elf.tmp" "$(OUT)/mlp.elf"
