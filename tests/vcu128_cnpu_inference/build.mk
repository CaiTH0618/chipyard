DATA_DIR ?= $(HOME)/proj/SimpleNNs/for_npu/$(MODEL)
PYTHON ?= python3
GROUP_TIMEOUT_CYCLES ?= 1000000000
ROOT := $(abspath ../..)
CFOS := $(ROOT)/software/cfos
FDT := $(ROOT)/toolchains/riscv-tools/riscv-isa-sim/fdt
OUT := $(CURDIR)/build
RUNTIME := $(ROOT)/tests/vcu128_cnpu_resnet50

.PHONY: build check
build:
	$(PYTHON) -B compile_$(MODEL).py "$(DATA_DIR)" "$(OUT)"
	$(MAKE) -C "$(CFOS)" app BUILD="$(OUT)/sdk" APP_ELF="$(OUT)/$(MODEL).elf.tmp" \
	  APP_SRCS="$(RUNTIME)/resnet50.c $(OUT)/assets.S $(CFOS)/firmware/string.c $(FDT)/fdt.c $(FDT)/fdt_ro.c $(FDT)/fdt_addresses.c" \
	  APP_FLAGS="-DGROUP_TIMEOUT_CYCLES=$(GROUP_TIMEOUT_CYCLES) -I$(OUT) -I$(ROOT)/generators/cnpu/software/include -I$(CFOS)/firmware -isystem $(FDT) -Wno-sign-compare"
	mv -- "$(OUT)/$(MODEL).elf.tmp" "$(OUT)/$(MODEL).elf"

check:
	$(PYTHON) -B ../vcu128_cnpu_inference/test_kernels.py
