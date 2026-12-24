.DEFAULT_GOAL := help

CHIPYARD_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
PYTHON ?= python3
CNPU_DATA_ROOT ?= $(HOME)/proj/SimpleNNs/for_npu
BUILD_DIR ?= $(CHIPYARD_ROOT)/build/cnpu_software
CNPU_CONFIG ?= VCU128QuadCNPUSharedSPMConfig
ifneq ($(CNPU_CONFIG),VCU128QuadCNPUSharedSPMConfig)
BUILD_DIR := $(BUILD_DIR)/$(CNPU_CONFIG)
endif
TARGET_JSON ?= $(HARDWARE_BUILD_DIR)/target.json
HARDWARE_BUILD_DIR := $(BUILD_DIR)
MODEL ?= pointnet
SEGMENT_LAYOUT ?= resident
SRAM_LIMITS ?=
SRAM_ARGS := $(if $(SRAM_LIMITS),--limits "$(abspath $(SRAM_LIMITS))")
SAMPLES ?= 0
MXU_SHAPES ?= fixed
ifeq ($(MXU_SHAPES),adaptive)
BUILD_DIR := $(BUILD_DIR)/adaptive
endif
SHAPE_ARGS := --shape-policy "$(MXU_SHAPES)"
ATTENTION_SHAPES ?= $(if $(filter adaptive,$(MXU_SHAPES)),1,0)
ATTENTION_PREFETCH ?= 1
ATTENTION_FUSE_DECODE ?= 1
TARGET_INPUTS := $(shell find "$(CHIPYARD_ROOT)/generators/chipyard/src/main/scala" \
    "$(CHIPYARD_ROOT)/generators/cnpu/src/main" \( -type d -o -name '*.scala' -o -name '*.properties' \)) \
    $(CHIPYARD_ROOT)/build.sbt $(MAKEFILE_LIST)
ONLINE_ROCKET := $(CHIPYARD_ROOT)/software/cnpu_software/online/rocket
CFOS := $(CHIPYARD_ROOT)/software/cfos
FDT := $(CHIPYARD_ROOT)/toolchains/riscv-tools/riscv-isa-sim/fdt
LLAMA := llama_3_2_1b
LLAMA_VALIDATOR ?= $(BUILD_DIR)/llama/validator
LLAMA_CHECKPOINT ?= $(HOME)/proj/SimpleNNs/checkpoints/$(LLAMA)
LLAMA_SCENARIO ?= benchmarks/llama/dialogue.json
LLAMA_PYTHON ?= $(HOME)/proj/SimpleNNs/.venv/bin/python
LLAMA_FLAGS := --model $(LLAMA) --data "$(CNPU_DATA_ROOT)/$(LLAMA)" --target "$(TARGET_JSON)" $(SRAM_ARGS)

.PHONY: help prepare check-data target compile check-model check
# The requested goals share the current target and model package.
.NOTPARALLEL:

help:
	@printf '%s\n' \
	    'make prepare     Check model export paths and create local build directories' \
	    'make check-data  Check source manifests for supported models' \
	    'make target      Export CNPU_CONFIG from Scala (default: VCU128QuadCNPUSharedSPMConfig)' \
	    'make compile     Compile MODEL (default: pointnet)' \
	    'make check-model Audit MODEL and interpret SAMPLES (default: 0)' \
	    'make serve-app  Build the four-core, two-context resident service' \
	    'make llama-compile Compile the full Llama prefill across the SRAM resource matrix' \
	    'make llama-validator Compile and check a real-weight single-layer Llama' \
	    'make llama-dialogue Run the configured dialogue in the single-layer Validator' \
	    'make check       Run offline CNPU inference regressions'

prepare: check-data
	mkdir -p -- "$(BUILD_DIR)/models" "$(BUILD_DIR)/runs"

check-data:
	@models=$$($(PYTHON) -B -c 'from offline.models import MODELS; print(*MODELS)') || exit; \
	missing=0; \
	for model in $$models; do \
	    manifest="$(CNPU_DATA_ROOT)/$$model/manifest.json"; \
	    if [ ! -f "$$manifest" ] || [ ! -r "$$manifest" ]; then \
	        printf 'Missing or unreadable model manifest: %s\n' "$$manifest" >&2; \
	        missing=1; \
	    fi; \
	done; \
	exit "$$missing"

target: $(TARGET_JSON)

$(TARGET_JSON): $(TARGET_INPUTS)
	CNPU_CONFIG="$(CNPU_CONFIG)" CNPU_TARGET_OUTPUT="$(abspath $@)" $(MAKE) -C "$(CHIPYARD_ROOT)/sims/verilator" launch-sbt \
	    SBT_COMMAND='chipyard/runMain chipyard.CNPUSoftwareTarget'

compile: target
	$(PYTHON) -B -m offline.compile --model "$(MODEL)" --data "$(CNPU_DATA_ROOT)/$(MODEL)" \
	    $(SRAM_ARGS) $(SHAPE_ARGS) --segment-layout "$(SEGMENT_LAYOUT)" --target "$(TARGET_JSON)" --output "$(BUILD_DIR)/models/$(MODEL)" $(if $(filter off,$(FUSION)),--no-neighbor-fusion)

check-model: target
	$(PYTHON) -B -m offline.check --model "$(MODEL)" --data "$(CNPU_DATA_ROOT)/$(MODEL)" \
	    --target "$(TARGET_JSON)" --bundle "$(BUILD_DIR)/models/$(MODEL)" --samples $(SAMPLES) $(SRAM_ARGS) \
	    $(if $(CORE_COUNTS),--core-counts $(CORE_COUNTS)) $(if $(CORE_MASKS),--core-masks $(CORE_MASKS)) \
	    $(if $(SHARED_SPM_MIB),--shared-spm-mib $(SHARED_SPM_MIB)) \
	    $(if $(SHARED_SPM_BASE),--shared-spm-base $(SHARED_SPM_BASE)) \
	    $(if $(RESOURCE_SEQUENCE),--resources $(RESOURCE_SEQUENCE)) $(if $(SEED),--seed $(SEED)) $(if $(filter spatial,$(REDUCTION)),--spatial-reduction)

check:
	$(PYTHON) -B -m unittest discover -s tests

.PHONY: llama-compile llama-validator llama-dialogue
llama-compile: target
	$(PYTHON) -B -m offline.compile $(LLAMA_FLAGS) $(SHAPE_ARGS) --kv-window 0 32 \
	    --output "$(BUILD_DIR)/models/$(LLAMA)"
	$(PYTHON) -B -m offline.check $(LLAMA_FLAGS) --bundle "$(BUILD_DIR)/models/$(LLAMA)" \
	    --resource-defaults all --audit-only $(if $(CORE_COUNTS),--core-counts $(CORE_COUNTS)) \
	    $(if $(SHARED_SPM_MIB),--shared-spm-mib $(SHARED_SPM_MIB))

llama-validator: target
	$(PYTHON) -B -m offline.compile $(LLAMA_FLAGS) $(SHAPE_ARGS) --full-resources-only --validation-layer \
	    --kv-window 0 32 --output "$(LLAMA_VALIDATOR)"
	$(PYTHON) -B -m offline.check $(LLAMA_FLAGS) --bundle "$(LLAMA_VALIDATOR)" \
	    --resource-defaults full --samples $(SAMPLES)

llama-dialogue: target
	HF_HUB_OFFLINE=1 "$(LLAMA_PYTHON)" -B -m offline.llama_sequence \
	    --data "$(CNPU_DATA_ROOT)/$(LLAMA)" --checkpoint "$(LLAMA_CHECKPOINT)" \
	    --target "$(TARGET_JSON)" $(or $(SRAM_ARGS),$(if $(wildcard $(BUILD_DIR)/resources.json),--limits "$(BUILD_DIR)/resources.json")) $(SHAPE_ARGS) \
	    --scenario "$(LLAMA_SCENARIO)" --build "$(BUILD_DIR)/llama/dialogue"

.PHONY: serve-app serve-pack serve-elf
serve-app: serve-pack serve-elf

serve-pack: target
	$(PYTHON) -B -m online.host.serve pack --build "$(BUILD_DIR)/serve" \
	    --target "$(TARGET_JSON)" --data "$(CNPU_DATA_ROOT)" $(SRAM_ARGS) $(SHAPE_ARGS)

serve-elf: target
	$(PYTHON) -B -m online.host.serve runtime --build "$(BUILD_DIR)/serve" --target "$(TARGET_JSON)" $(SHAPE_ARGS)
	$(MAKE) -C "$(CFOS)" app BUILD="$(BUILD_DIR)/serve/sdk" APP_ELF="$(BUILD_DIR)/serve/online/app.elf" \
	    APP_SRCS="$(ONLINE_ROCKET)/serve.c $(ONLINE_ROCKET)/serve_registry.c $(ONLINE_ROCKET)/serve_scheduler.c $(ONLINE_ROCKET)/serve_llama.c $(ONLINE_ROCKET)/serve_llama_attention.c $(ONLINE_ROCKET)/llama_bind.c $(ONLINE_ROCKET)/membw.c $(ONLINE_ROCKET)/membw_bench.c $(ONLINE_ROCKET)/experiment.c $(ONLINE_ROCKET)/runtime.c firmware/string.c $(addprefix $(FDT)/,fdt.c fdt_ro.c fdt_addresses.c)" \
	    APP_FLAGS="-DCNPU_ATTENTION_SHAPES=$(ATTENTION_SHAPES) -DCNPU_ATTENTION_PREFETCH=$(ATTENTION_PREFETCH) -DCNPU_ATTENTION_FUSE_DECODE=$(ATTENTION_FUSE_DECODE) -DCNPU_SERVE -DLEASE_BYTES=1048576 -DVOCAB=128256 -I$(BUILD_DIR)/serve/online -I$(CHIPYARD_ROOT)/generators/cnpu/software/include -Ifirmware -isystem $(FDT) -Wno-sign-compare"
