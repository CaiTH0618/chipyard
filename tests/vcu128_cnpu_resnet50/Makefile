DATA_DIR ?= $(HOME)/proj/SimpleNNs/for_npu/resnet50
PYTHON ?= python3
GROUP_TIMEOUT_CYCLES ?= 1000000000
ROOT := $(abspath ../..)
CFOS := $(ROOT)/software/cfos
FDT := $(ROOT)/toolchains/riscv-tools/riscv-isa-sim/fdt
OUT := $(CURDIR)/build

.PHONY: build check
build:
	$(PYTHON) -B compile_model.py "$(DATA_DIR)" "$(OUT)"
	$(MAKE) -C "$(CFOS)" app BUILD="$(OUT)/sdk" APP_ELF="$(OUT)/resnet50.elf.tmp" \
	  APP_SRCS="$(CURDIR)/resnet50.c $(OUT)/assets.S $(CFOS)/firmware/string.c $(FDT)/fdt.c $(FDT)/fdt_ro.c $(FDT)/fdt_addresses.c" \
	  APP_FLAGS="-DGROUP_TIMEOUT_CYCLES=$(GROUP_TIMEOUT_CYCLES) -I$(OUT) -I$(ROOT)/generators/cnpu/software/include -I$(CFOS)/firmware -isystem $(FDT) -Wno-sign-compare"
	mv -- "$(OUT)/resnet50.elf.tmp" "$(OUT)/resnet50.elf"

check:
	$(PYTHON) -B -m unittest -v test_resnet50
