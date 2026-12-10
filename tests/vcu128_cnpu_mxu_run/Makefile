ROOT := $(abspath ../../)
BUILD ?= $(ROOT)/build/cnpu_software/context_rtl
CONFIG := VCU128QuadCNPUSharedSPMConfig
SIMULATOR := $(BUILD)/quad_mxu_run_sim

.PHONY: check
check:
	mkdir -p "$(BUILD)"
	$(MAKE) -C "$(ROOT)/sims/verilator" CONFIG=$(CONFIG) MODEL=QuadMXURunHarness \
	    sim="$(SIMULATOR)" model_dir="$(SIMULATOR).obj" BINARY=none \
	    SIM_FLAGS="+no_hart0_msip +verbose +max-cycles=100000" \
	    run-binary-fast

# Replays the first MobileNetV2 segment of a matching Quad bundle.
SEED ?= 42
DATA ?= $(HOME)/proj/SimpleNNs/for_npu/mobilenet_v2
TRACE ?= $(BUILD)/segment.bin
REPLAY_LOG ?= $(basename $(TRACE)).log
TARGET_JSON ?= $(BUILD)/target.json

.PHONY: segment segment-sim target
segment: target
	test -n "$(BUNDLE)"
	mkdir -p "$(dir $(TRACE))"
	PYTHONPATH="$(ROOT)/software/cnpu_software" python3 -B segment_trace.py "$(BUNDLE)" "$(DATA)" "$(TRACE)" --target "$(TARGET_JSON)"
	$(MAKE) segment-sim
	"$(SIMULATOR)" +permissive +no_hart0_msip +verbose +max-cycles=10000000 \
	    $(if $(SEED),+verilator+seed+$(SEED)) +quad_mxu_trace="$(TRACE)" +quad_mxu_memory="$(basename $(TRACE)).hbm" +permissive-off none \
	    > "$(REPLAY_LOG)" 2>&1 || { cat "$(REPLAY_LOG)"; exit 1; }
	grep -F 'Quad segment cycles (START to DONE poll):' "$(REPLAY_LOG)"
	grep -F 'Quad segment output and ACK checks passed' "$(REPLAY_LOG)"

segment-sim:
	mkdir -p "$(BUILD)"
	$(MAKE) -C "$(ROOT)/sims/verilator" CONFIG=$(CONFIG) \
	    MODEL=QuadMXURunHarness sim="$(SIMULATOR)" model_dir="$(SIMULATOR).obj"

target:
	$(MAKE) -C "$(ROOT)/software/cnpu_software" target TARGET_JSON="$(abspath $(TARGET_JSON))"
