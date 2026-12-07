MODEL := vit_b_16
include ../vcu128_cnpu_inference/build.mk

check-vit:
	$(PYTHON) -B test_vit_b_16.py

check: check-vit
