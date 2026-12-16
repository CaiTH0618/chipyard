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
ONLINE_SOLO ?=
ONLINE_SAMPLE ?= 0
ONLINE_MODELS ?= $(BUILD_DIR)/models
LLAMA := llama_3_2_1b
LLAMA_VALIDATOR ?= $(BUILD_DIR)/llama/validator
LLAMA_CHECKPOINT ?= $(HOME)/proj/SimpleNNs/checkpoints/$(LLAMA)
LLAMA_SCENARIO ?= benchmarks/llama/dialogue.json
LLAMA_PYTHON ?= $(HOME)/proj/SimpleNNs/.venv/bin/python
LLAMA_FLAGS := --model $(LLAMA) --data "$(CNPU_DATA_ROOT)/$(LLAMA)" --target "$(TARGET_JSON)" $(SRAM_ARGS)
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
	    'make serve-app  Build the resident CNPU service' \
	    'make llama-compile Compile the full Llama prefill across the SRAM resource matrix' \
	    'make llama-validator Compile and check a real-weight single-layer Llama' \
	    'make llama-dialogue Run the configured dialogue in the single-layer Validator' \
	    'make llama-chat-app Build the interactive Llama CFOS application' \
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
	    $(if $(ONLINE_SOLO),--solo $(ONLINE_SOLO) --sample $(ONLINE_SAMPLE),--pair $(ONLINE_PAIR) --samples $(ONLINE_SAMPLES)) \
	    --warmup-iters $(ONLINE_WARMUP_ITERS) --min-iters $(ONLINE_MIN_ITERS) --repeat "$(ONLINE_REPEAT)" \
	    $(if $(ONLINE_CORE_RATIO),--core-ratio "$(ONLINE_CORE_RATIO)") $(if $(ONLINE_CASES),--cases $(ONLINE_CASES))

online-app: online-pack
	$(MAKE) -C "$(CFOS)" app BUILD="$(ONLINE)/sdk" APP_ELF="$(ONLINE)/app.elf" \
	    APP_LIBS="-Wl,--undefined=cnpu_plan" \
	    APP_SRCS="$(ONLINE_ROCKET)/experiment.c $(ONLINE_ROCKET)/experiment_main.c $(ONLINE_ROCKET)/runtime.c $(ONLINE)/assets.S firmware/string.c $(addprefix $(FDT)/,fdt.c fdt_ro.c fdt_addresses.c)" \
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


.PHONY: llama-compile llama-validator llama-dialogue
llama-compile: target
	$(PYTHON) -B -m offline.compile $(LLAMA_FLAGS) --kv-window 0 32 \
	    --output "$(BUILD_DIR)/models/$(LLAMA)"
	$(PYTHON) -B -m offline.check $(LLAMA_FLAGS) --bundle "$(BUILD_DIR)/models/$(LLAMA)" \
	    --core-counts $(or $(CORE_COUNTS),1 2 3 4) \
	    --shared-spm-mib $(or $(SHARED_SPM_MIB),0 0.25 0.5 0.75 1) --audit-only

llama-validator: target
	$(PYTHON) -B -m offline.compile $(LLAMA_FLAGS) --full-resources-only --validation-layer \
	    --kv-window 0 32 --output "$(LLAMA_VALIDATOR)"
	$(PYTHON) -B -m offline.check $(LLAMA_FLAGS) --bundle "$(LLAMA_VALIDATOR)" \
	    --core-counts 4 --shared-spm-mib 1 --samples $(SAMPLES)

llama-dialogue: target
	HF_HUB_OFFLINE=1 "$(LLAMA_PYTHON)" -B -m offline.llama_sequence \
	    --data "$(CNPU_DATA_ROOT)/$(LLAMA)" --checkpoint "$(LLAMA_CHECKPOINT)" \
	    --target "$(TARGET_JSON)" --limits "$(if $(SRAM_LIMITS),$(abspath $(SRAM_LIMITS)),$(BUILD_DIR)/resources.json)" \
	    --scenario "$(LLAMA_SCENARIO)" --build "$(BUILD_DIR)/llama/dialogue"

LLAMA_SCRIPT_BUILD ?= $(abspath $(BUILD_DIR)/llama/scripted)
LLAMA_DIAGNOSTICS ?= 0
.PHONY: llama-scripted-app
llama-scripted-app: target
	HF_HUB_OFFLINE=1 "$(LLAMA_PYTHON)" -B -m online.host.llama \
	    --data "$(CNPU_DATA_ROOT)/$(LLAMA)" --checkpoint "$(LLAMA_CHECKPOINT)" \
	    --target "$(TARGET_JSON)" --limits "$(if $(SRAM_LIMITS),$(abspath $(SRAM_LIMITS)),$(BUILD_DIR)/resources.json)" \
	    --scenario "$(LLAMA_SCENARIO)" --build "$(LLAMA_SCRIPT_BUILD)" $(if $(filter 1,$(LLAMA_DIAGNOSTICS)),--diagnostics)
	$(MAKE) -C "$(CFOS)" app BUILD="$(LLAMA_SCRIPT_BUILD)/sdk" APP_ELF="$(LLAMA_SCRIPT_BUILD)/app.elf" \
	    APP_SRCS="$(ONLINE_ROCKET)/llama.c $(ONLINE_ROCKET)/llama_session.c $(ONLINE_ROCKET)/llama_bind.c $(ONLINE_ROCKET)/runtime.c $(LLAMA_SCRIPT_BUILD)/assets.S firmware/string.c" \
	    APP_FLAGS="-I$(LLAMA_SCRIPT_BUILD) -I$(CHIPYARD_ROOT)/generators/cnpu/software/include -Ifirmware"

LLAMA_CHAT_BUILD ?= $(abspath $(BUILD_DIR)/llama/interactive)
.PHONY: llama-chat-app
llama-chat-app: target
	HF_HUB_OFFLINE=1 "$(LLAMA_PYTHON)" -B -m online.host.llama_chat prepare \
	    --data "$(CNPU_DATA_ROOT)/$(LLAMA)" --target "$(TARGET_JSON)" --build "$(LLAMA_CHAT_BUILD)" \
	    --limits "$(if $(SRAM_LIMITS),$(abspath $(SRAM_LIMITS)),$(BUILD_DIR)/resources.json)"
	$(MAKE) -C "$(CFOS)" app BUILD="$(LLAMA_CHAT_BUILD)/sdk" APP_ELF="$(LLAMA_CHAT_BUILD)/app.elf" \
	    APP_SRCS="$(ONLINE_ROCKET)/llama_chat.c $(ONLINE_ROCKET)/llama_session.c $(ONLINE_ROCKET)/llama_bind.c $(ONLINE_ROCKET)/runtime.c $(LLAMA_CHAT_BUILD)/assets.S firmware/string.c" \
	    APP_FLAGS="-I$(LLAMA_CHAT_BUILD) -I$(CHIPYARD_ROOT)/generators/cnpu/software/include -Ifirmware"

SERVE_LLAMA ?= 1
.PHONY: serve-app serve-elf
serve-app: target
	$(PYTHON) -B -m online.host.serve pack --build "$(BUILD_DIR)/serve" \
	    --target "$(TARGET_JSON)" --data "$(CNPU_DATA_ROOT)" $(SRAM_ARGS) $(if $(filter 0,$(SERVE_LLAMA)),--vision-only)
	$(MAKE) serve-elf

serve-elf:
	$(MAKE) -C "$(CFOS)" app BUILD="$(BUILD_DIR)/serve/sdk" APP_ELF="$(BUILD_DIR)/serve/online/app.elf" \
	    APP_LIBS="-Wl,--undefined=cnpu_plan" \
	    APP_SRCS="$(ONLINE_ROCKET)/serve.c $(ONLINE_ROCKET)/serve_scheduler.c $(ONLINE_ROCKET)/serve_llama.c $(ONLINE_ROCKET)/serve_llama_attention.c $(ONLINE_ROCKET)/llama_bind.c $(ONLINE_ROCKET)/membw.c $(ONLINE_ROCKET)/experiment.c $(ONLINE_ROCKET)/runtime.c $(BUILD_DIR)/serve/online/assets.S firmware/string.c $(addprefix $(FDT)/,fdt.c fdt_ro.c fdt_addresses.c)" \
	    APP_FLAGS="-DCNPU_SERVE -DLEASE_BYTES=1048576 -DVOCAB=128256 -I$(BUILD_DIR)/serve/online -I$(CHIPYARD_ROOT)/generators/cnpu/software/include -Ifirmware -isystem $(FDT) -Wno-sign-compare"
