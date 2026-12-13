.DEFAULT_GOAL := help

CHIPYARD_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
PYTHON ?= python3
CNPU_DATA_ROOT ?= $(HOME)/proj/SimpleNNs/for_npu
BUILD_DIR ?= $(CHIPYARD_ROOT)/build/cnpu_software
TARGET_JSON ?= $(BUILD_DIR)/target.json
MODEL ?= pointnet
SEGMENT_LAYOUT ?= resident
SRAM_LIMITS ?=
SRAM_ARGS := $(if $(SRAM_LIMITS),--limits "$(abspath $(SRAM_LIMITS))")
SAMPLES ?= 0
TARGET_INPUTS := $(shell find "$(CHIPYARD_ROOT)/generators/chipyard/src/main/scala" \
    "$(CHIPYARD_ROOT)/generators/cnpu/src/main" \( -type d -o -name '*.scala' -o -name '*.properties' \)) \
    $(CHIPYARD_ROOT)/build.sbt $(MAKEFILE_LIST)
ONLINE := $(abspath $(BUILD_DIR))/online
ONLINE_ROCKET := $(CHIPYARD_ROOT)/software/cnpu_software/online/rocket
CFOS := $(CHIPYARD_ROOT)/software/cfos
FDT := $(CHIPYARD_ROOT)/toolchains/riscv-tools/riscv-isa-sim/fdt
ONLINE_SAMPLES ?= 0 0
ONLINE_PAIR ?= pointnet mobilenet_v2
ONLINE_MODELS ?= $(BUILD_DIR)/models
ONLINE_CORE_RATIO ?=
ONLINE_REPEAT ?= 0
ONLINE_WARMUP_ITERS ?= 1
ONLINE_MIN_ITERS ?= 10
STATIC_BUILD_DIR ?=
MEM_BW := $(abspath $(BUILD_DIR))/mem_bw
MEM_BW_SRC := $(CHIPYARD_ROOT)/software/cnpu_software/benchmarks/mem_bw

.PHONY: help prepare check-data target compile check-model online-pack online-app static-apps mem-bw-app check
# The requested goals share the current target and model package.
.NOTPARALLEL:

help:
	@printf '%s\n' \
	    'make prepare     Check model export paths and create local build directories' \
	    'make check-data  Check source manifests for supported models' \
	    'make target      Export the Quad compiler target from Scala' \
	    'make compile     Compile MODEL (default: pointnet)' \
	    'make check-model Audit MODEL and interpret SAMPLES (default: 0)' \
	    'make online-app Build the CFOS context experiment' \
	    'make static-apps Build all nine static-partition batches' \
	    'make mem-bw-app Build the synthetic CFOS memory bandwidth experiment' \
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
	CNPU_TARGET_OUTPUT="$(abspath $@)" $(MAKE) -C "$(CHIPYARD_ROOT)/sims/verilator" launch-sbt \
	    SBT_COMMAND='chipyard/runMain chipyard.CNPUSoftwareTarget'

compile: target
	$(PYTHON) -B -m offline.compile --model "$(MODEL)" --data "$(CNPU_DATA_ROOT)/$(MODEL)" \
	    $(SRAM_ARGS) --segment-layout "$(SEGMENT_LAYOUT)" --target "$(TARGET_JSON)" --output "$(BUILD_DIR)/models/$(MODEL)" $(if $(filter off,$(FUSION)),--no-neighbor-fusion)

check-model: target
	$(PYTHON) -B -m offline.check --model "$(MODEL)" --data "$(CNPU_DATA_ROOT)/$(MODEL)" \
	    --target "$(TARGET_JSON)" --bundle "$(BUILD_DIR)/models/$(MODEL)" --samples $(SAMPLES) $(SRAM_ARGS) \
	    $(if $(CORE_COUNTS),--core-counts $(CORE_COUNTS)) $(if $(CORE_MASKS),--core-masks $(CORE_MASKS)) \
	    $(if $(SHARED_SPM_MIB),--shared-spm-mib $(SHARED_SPM_MIB)) \
	    $(if $(SHARED_SPM_BASE),--shared-spm-base $(SHARED_SPM_BASE)) \
	    $(if $(RESOURCE_SEQUENCE),--resources $(RESOURCE_SEQUENCE)) $(if $(SEED),--seed $(SEED)) $(if $(filter spatial,$(REDUCTION)),--spatial-reduction)

online-pack: target
	$(PYTHON) -B -m online.host --build "$(BUILD_DIR)" pack --data "$(CNPU_DATA_ROOT)" \
	    --target "$(TARGET_JSON)" --models "$(ONLINE_MODELS)" $(SRAM_ARGS) \
	    --pair $(ONLINE_PAIR) --samples $(ONLINE_SAMPLES) \
	    --warmup-iters $(ONLINE_WARMUP_ITERS) --min-iters $(ONLINE_MIN_ITERS) --repeat "$(ONLINE_REPEAT)" \
	    $(if $(ONLINE_CORE_RATIO),--core-ratio "$(ONLINE_CORE_RATIO)") $(if $(ONLINE_CASES),--cases $(ONLINE_CASES))

online-app: online-pack
	$(MAKE) -C "$(CFOS)" app BUILD="$(ONLINE)/sdk" APP_ELF="$(ONLINE)/app.elf" \
	    APP_LIBS="-Wl,--undefined=cnpu_plan" \
	    APP_SRCS="$(ONLINE_ROCKET)/experiment.c $(ONLINE_ROCKET)/runtime.c $(ONLINE)/assets.S firmware/string.c $(addprefix $(FDT)/,fdt.c fdt_ro.c fdt_addresses.c)" \
	    APP_FLAGS="-I$(ONLINE) -I$(CHIPYARD_ROOT)/generators/cnpu/software/include -Ifirmware -isystem $(FDT) -Wno-sign-compare"

static-apps: target
	@set -e; \
	pair_id=$$($(PYTHON) -B -m online.host pair-id --pair $(ONLINE_PAIR)); \
	static_dir=$(if $(STATIC_BUILD_DIR),"$(abspath $(STATIC_BUILD_DIR))","$(abspath $(BUILD_DIR))/static_partition/pairs/$$pair_id"); \
	for spec in 1:3=1_3 2:2=2_2 3:1=3_1; do \
	    ratio=$${spec%=*}; tag=$${spec#*=}; \
	    for repeat in 0 1 2; do \
	        $(MAKE) --no-print-directory online-app \
	            BUILD_DIR="$$static_dir/$$tag/repeat_$$repeat" \
	            TARGET_JSON="$(abspath $(TARGET_JSON))" ONLINE_MODELS="$(abspath $(ONLINE_MODELS))" \
	            CNPU_DATA_ROOT="$(CNPU_DATA_ROOT)" SRAM_LIMITS="$(SRAM_LIMITS)" \
	            ONLINE_PAIR="$(ONLINE_PAIR)" ONLINE_SAMPLES="$(ONLINE_SAMPLES)" ONLINE_WARMUP_ITERS="$(ONLINE_WARMUP_ITERS)" \
	            ONLINE_MIN_ITERS="$(ONLINE_MIN_ITERS)" ONLINE_CORE_RATIO="$$ratio" ONLINE_REPEAT="$$repeat"; \
	        cp "$(abspath $(TARGET_JSON))" "$$static_dir/$$tag/repeat_$$repeat/target.json"; \
	        $(if $(SRAM_LIMITS),cp "$(abspath $(SRAM_LIMITS))" "$$static_dir/$$tag/repeat_$$repeat/resources.json";) \
	    done; \
	done; \
	$(PYTHON) -B -m online.host manifest --directory "$$static_dir"

check:
	$(PYTHON) -B -m unittest discover -s tests

mem-bw-app: target
	mkdir -p -- "$(MEM_BW)"
	$(PYTHON) -B "$(MEM_BW_SRC)/run.py" --target "$(TARGET_JSON)" header "$(MEM_BW)/membw_target.h"
	$(MAKE) -C "$(CFOS)" app BUILD="$(MEM_BW)/sdk" APP_ELF="$(MEM_BW)/experiment.elf" \
	    APP_SRCS="$(MEM_BW_SRC)/experiment.c firmware/string.c $(addprefix $(FDT)/,fdt.c fdt_ro.c fdt_addresses.c)" \
	    APP_FLAGS="-I$(MEM_BW) -I$(CHIPYARD_ROOT)/generators/cnpu/software/include -Ifirmware -isystem $(FDT) -Wno-sign-compare"
