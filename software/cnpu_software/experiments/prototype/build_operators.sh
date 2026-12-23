#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
root=$(realpath ../..)
dest="$root/build/cnpu_software/operators"
fdt="$root/toolchains/riscv-tools/riscv-isa-sim/fdt"
mkdir -p "$dest"
make -C ../cfos app BUILD="$dest/sdk" APP_ELF="$dest/measure.elf" \
 APP_SRCS="$PWD/experiments/prototype/operators.c firmware/string.c $fdt/fdt.c $fdt/fdt_ro.c $fdt/fdt_addresses.c" \
 APP_FLAGS="-DCNPU_SERVE -DLEASE_BYTES=1048576 -DVOCAB=128256 -I$PWD/online/rocket -I$root/build/cnpu_software/validation/fixed/serve/online -I$root/generators/cnpu/software/include -Ifirmware -isystem $fdt -Wno-sign-compare"
