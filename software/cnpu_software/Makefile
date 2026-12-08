.DEFAULT_GOAL := help

CHIPYARD_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
PYTHON ?= python3
CNPU_DATA_ROOT ?= $(HOME)/proj/SimpleNNs/for_npu
BUILD_DIR ?= $(CHIPYARD_ROOT)/build/cnpu_software
MODELS := pointnet resnet50 mobilenet_v2 vit_b_16

.PHONY: help prepare check-data check

help:
	@printf '%s\n' \
	    'make prepare     Check model export paths and create local build directories' \
	    'make check-data  Check source manifests for the four models' \
	    'make check       Run the existing offline CNPU inference regressions'

prepare: check-data
	mkdir -p -- "$(BUILD_DIR)/models" "$(BUILD_DIR)/runs"

check-data:
	@missing=0; \
	for model in $(MODELS); do \
	    manifest="$(CNPU_DATA_ROOT)/$$model/manifest.json"; \
	    if [ ! -f "$$manifest" ] || [ ! -r "$$manifest" ]; then \
	        printf 'Missing or unreadable model manifest: %s\n' "$$manifest" >&2; \
	        missing=1; \
	    fi; \
	done; \
	exit "$$missing"

check:
	$(PYTHON) -B "$(CHIPYARD_ROOT)/tests/vcu128_cnpu_inference/test_kernels.py"
	$(PYTHON) -B "$(CHIPYARD_ROOT)/tests/vcu128_cnpu_resnet50/test_resnet50.py"
	$(PYTHON) -B "$(CHIPYARD_ROOT)/tests/vcu128_cnpu_vit_b_16/test_vit_b_16.py"
