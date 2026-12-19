ROOT := $(abspath ../../)
CONFIG ?= VCU128QuadCNPUSharedSPMConfig
BUILD ?= $(ROOT)/build/cnpu_software/context_rtl$(if $(filter-out VCU128QuadCNPUSharedSPMConfig,$(CONFIG)),/$(CONFIG))
SIMULATOR := $(BUILD)/quad_mxu_run_sim

.PHONY: check
check:
	mkdir -p "$(BUILD)"
	$(MAKE) -C "$(ROOT)/sims/verilator" CONFIG=$(CONFIG) MODEL=QuadMXURunHarness \
	    sim="$(SIMULATOR)" model_dir="$(SIMULATOR).obj" BINARY=none \
	    SIM_FLAGS="+no_hart0_msip +verbose +max-cycles=100000" \
	    run-binary-fast

# Replays segments from a matching Quad bundle.
SEED ?= 42
SEGMENT_MODEL ?= mobilenet_v2
DATA ?= $(HOME)/proj/SimpleNNs/for_npu/$(SEGMENT_MODEL)
TRACE ?= $(BUILD)/segment.bin
REPLAY_LOG ?= $(basename $(TRACE))$(if $(strip $(HBM_RATE)),-hbm-$(HBM_RATE)).log
TARGET_JSON ?= $(BUILD)/target.json
SEGMENT_CORES ?= 4
SEGMENT_SHARED_KIB ?= 512
SEGMENT_SAMPLE ?= 0
SEGMENT_INDEX ?= 0
SEGMENT_MAX_CYCLES ?= 10000000
# Milli-bytes per memory clock. An explicit zero measures with the cap bypassed.
HBM_RATE ?=
SEGMENT_AXITRACE = $(if $(strip $(HBM_RATE)),$(TRACE).hbm-$(HBM_RATE),$(TRACE))

.PHONY: segment segment-sim target
segment: target segment-sim
	test -n "$(BUNDLE)"
	mkdir -p "$(dir $(TRACE))"
	PYTHONPATH="$(ROOT)/software/cnpu_software" "$(PYTHON)" -B segment_trace.py "$(BUNDLE)" "$(DATA)" "$(TRACE)" \
	    --target "$(TARGET_JSON)" --model "$(SEGMENT_MODEL)" --cores "$(SEGMENT_CORES)" \
	    --shared-kib "$(SEGMENT_SHARED_KIB)" --sample "$(SEGMENT_SAMPLE)" --segment-index "$(SEGMENT_INDEX)" \
	    $(if $(filter 1,$(ALL_SEGMENTS)),--all-segments)
ifneq ($(strip $(HBM_RATE)),)
	PYTHONPATH="$(ROOT)/software/cnpu_software" "$(PYTHON)" -B replay_bandwidth.py "$(TRACE)" "$(SEGMENT_AXITRACE)" --rate "$(HBM_RATE)"
endif
	bash -o pipefail -c '"$$@" 2>&1 | awk '\''!/^C[0-9]+: / { print; fflush() }'\''' _ \
	    "$(SIMULATOR)" +permissive +no_hart0_msip +verbose +max-cycles=$(SEGMENT_MAX_CYCLES) \
	    $(if $(SEED),+verilator+seed+$(SEED)) +quad_mxu_trace="$(SEGMENT_AXITRACE)" +quad_mxu_memory="$(basename $(TRACE)).hbm" +permissive-off none \
	    > "$(REPLAY_LOG)" 2>&1 || { cat "$(REPLAY_LOG)"; exit 1; }
	grep -F 'Quad segment cycles (START to DONE poll):' "$(REPLAY_LOG)"
	grep -F 'Quad segment output and ACK checks passed' "$(REPLAY_LOG)"

segment-sim:
	mkdir -p "$(BUILD)"
	$(MAKE) -C "$(ROOT)/sims/verilator" CONFIG=$(CONFIG) \
	    MODEL=QuadMXURunHarness sim="$(SIMULATOR)" model_dir="$(SIMULATOR).obj"

target:
	$(MAKE) -C "$(ROOT)/software/cnpu_software" target CNPU_CONFIG="$(CONFIG)" TARGET_JSON="$(abspath $(TARGET_JSON))"


LLAMA_PYTHON ?= $(HOME)/proj/SimpleNNs/.venv/bin/python
LLAMA_CHECKPOINT ?= $(HOME)/proj/SimpleNNs/checkpoints/llama_3_2_1b
LLAMA_DATA ?= $(HOME)/proj/SimpleNNs/for_npu/llama_3_2_1b
LLAMA_SCENARIO ?= $(ROOT)/software/cnpu_software/benchmarks/llama/dialogue.json
LLAMA_LIMITS ?= $(ROOT)/build/cnpu_software/resources.json
LLAMA_TRACE ?= $(BUILD)/llama_kv.bin
LLAMA_RESPONSES ?=

.PHONY: llama-cache
llama-cache: target segment-sim
	PYTHONPATH="$(ROOT)/software/cnpu_software" HF_HUB_OFFLINE=1 "$(LLAMA_PYTHON)" -B llama_cache_trace.py \
	    --target "$(TARGET_JSON)" --limits "$(LLAMA_LIMITS)" --scenario "$(LLAMA_SCENARIO)" \
	    --checkpoint "$(LLAMA_CHECKPOINT)" --data "$(LLAMA_DATA)" --last-query-only --trace "$(LLAMA_TRACE)" \
	    $(if $(LLAMA_RESPONSES),--responses "$(LLAMA_RESPONSES)")
	stdbuf -oL "$(SIMULATOR)" +permissive +no_hart0_msip +max-cycles=1000000 \
	    $(if $(SEED),+verilator+seed+$(SEED)) +quad_mxu_trace="$(LLAMA_TRACE)" \
	    +quad_mxu_memory="$(basename $(LLAMA_TRACE)).hbm" +permissive-off none \
	    > "$(basename $(LLAMA_TRACE)).log" 2>&1 || { cat "$(basename $(LLAMA_TRACE)).log"; exit 1; }
	grep -F 'Quad segment output and ACK checks passed' "$(basename $(LLAMA_TRACE)).log"


ATTENTION_PREFIX ?= 127
ATTENTION_ROWS ?= 1
ATTENTION_SHAPES ?= 0
ATTENTION_PREFETCH ?= 1
ATTENTION_FUSE_DECODE ?= 1
ATTENTION_ROCKET ?= 0
ATTENTION_WARM_CACHE ?= 0
ATTENTION_MAX_CYCLES ?= 2000000
ATTENTION_DIR ?= $(BUILD)/attention-$(ATTENTION_PREFIX)-$(ATTENTION_ROWS)-$(ATTENTION_SHAPES)-$(ATTENTION_PREFETCH)-$(ATTENTION_FUSE_DECODE)-$(ATTENTION_ROCKET)-$(ATTENTION_WARM_CACHE)
PYTHON ?= python3

.PHONY: shaped-attention
shaped-attention: target segment-sim
	PYTHONPATH="$(ROOT)/software/cnpu_software" "$(PYTHON)" -B shaped_attention_trace.py "$(ATTENTION_DIR)" \
	    --target "$(TARGET_JSON)" --prefix "$(ATTENTION_PREFIX)" --rows "$(ATTENTION_ROWS)" \
	    --shapes "$(ATTENTION_SHAPES)" $(if $(filter 0,$(ATTENTION_PREFETCH)),--serial) \
	    $(if $(filter 0,$(ATTENTION_FUSE_DECODE)),--unfused) $(if $(filter 1,$(ATTENTION_ROCKET)),--rocket) \
	    $(if $(filter 1,$(ATTENTION_WARM_CACHE)),--warm-cache)
	"$(SIMULATOR)" +permissive +no_hart0_msip +verbose +max-cycles=$(ATTENTION_MAX_CYCLES) \
	    +quad_mxu_trace="$(ATTENTION_DIR)/trace.bin" +quad_mxu_memory="$(ATTENTION_DIR)/memory.bin" \
	    +permissive-off none > "$(ATTENTION_DIR)/rtl.log" 2>&1
	PYTHONPATH="$(ROOT)/software/cnpu_software" "$(PYTHON)" -B shaped_attention_trace.py "$(ATTENTION_DIR)" \
	    --check-log "$(ATTENTION_DIR)/rtl.log"

# Replays one exported operator on generated activations with the production compiler.
OP_MODEL ?= pointnet
OP_NAME ?= relu_16
OP_DATA ?= $(HOME)/proj/SimpleNNs/for_npu/$(OP_MODEL)
OP_CORES ?= 4
OP_PRIVATE_KIB ?= 128
OP_SHARED_KIB ?= 0
OP_SHAPES ?= fixed
OP_PIPELINE ?= 1
OP_TOKENS ?= 32
OP_TRACE ?= $(BUILD)/operator-$(OP_MODEL)-$(OP_NAME)-$(OP_CORES)-$(OP_PRIVATE_KIB)-$(OP_SHARED_KIB)-$(OP_SHAPES)-$(OP_PIPELINE)-$(OP_ROWS)-$(OP_TOKENS)/trace.bin
OP_MAX_CYCLES ?= 2000000
OP_AXITRACE = $(if $(strip $(HBM_RATE)),$(OP_TRACE).hbm-$(HBM_RATE),$(OP_TRACE))
OP_REPLAY_LOG ?= $(basename $(OP_TRACE))$(if $(strip $(HBM_RATE)),-hbm-$(HBM_RATE)).log

.PHONY: operator
operator: target segment-sim
	PYTHONPATH="$(ROOT)/software/cnpu_software" "$(PYTHON)" -B operator_trace.py "$(OP_TRACE)" \
	    --target "$(TARGET_JSON)" --data "$(OP_DATA)" --model "$(OP_MODEL)" --operator "$(OP_NAME)" \
	    --cores "$(OP_CORES)" --private-kib "$(OP_PRIVATE_KIB)" --shared-kib "$(OP_SHARED_KIB)" --shape-policy "$(OP_SHAPES)" \
	    --tokens "$(OP_TOKENS)" $(if $(OP_ROWS),--rows "$(OP_ROWS)") $(if $(filter 0,$(OP_PIPELINE)),--no-shaped-pipeline)
ifneq ($(strip $(HBM_RATE)),)
	PYTHONPATH="$(ROOT)/software/cnpu_software" "$(PYTHON)" -B replay_bandwidth.py "$(OP_TRACE)" "$(OP_AXITRACE)" --rate "$(HBM_RATE)"
endif
	"$(SIMULATOR)" +permissive +no_hart0_msip +verbose +max-cycles=$(OP_MAX_CYCLES) \
	    +quad_mxu_trace="$(OP_AXITRACE)" +quad_mxu_memory="$(basename $(OP_TRACE)).hbm" +permissive-off none \
	    > "$(OP_REPLAY_LOG)" 2>&1
	PYTHONPATH="$(ROOT)/software/cnpu_software" "$(PYTHON)" -B operator_trace.py "$(OP_TRACE)" \
	    --check-log "$(OP_REPLAY_LOG)"
