# Chipyard FPGA OS (CFOS)

CFOS is a small RV64 M-mode runtime. It starts once per board reset and runs
one replaceable experiment ELF at a time. Every hart starts in the same
firmware; hart 0 discovers enabled Rocket harts from the live BootROM DTB and
waits for them to report their actual IDs. The current BootROM contract is
dense hart IDs starting at 0. CFOS reserves slots for up to 16 harts on the VCU128 SRAM profile.

The runtime handles only CPU dispatch and results. An experiment receives the
original DTB pointer and owns any accelerator discovery, MMIO and cleanup.

## Build

From the Chipyard root, activate the Chipyard environment first.

```sh
source ~/miniforge3/etc/profile.d/conda.sh
source env.sh
source scripts/chipyard-build-resources.sh
make -C software/cfos all examples
```

The build uses `riscv64-unknown-elf-gcc` and the read-only portion of the
libfdt already in Chipyard.

## Host Python environment

Create a dedicated CFOS venv once. The Host tool and its tests use Python
3.10+ with `pyelftools`.

```sh
cd /home/caitianhao/proj/chipyard/software/cfos
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Invoke `.venv/bin/python` directly so the Chipyard Conda environment can
stay active for cross-compilation.

## Run on the current VCU128

Use the VCU128 bitstream with the 128 KiB CFOS SRAM mapped through XDMA
and BAR-based START targeting `0x08000000`. If a previous program already consumed START, restore
it once by resetting or reprogramming the FPGA and recovering PCIe using the
usual board procedure. Then run the following from the CFOS directory.

```sh
cd /home/caitianhao/proj/chipyard/software/cfos
cfos_python=.venv/bin/python
"$cfos_python" cfos.py boot
"$cfos_python" cfos.py status
"$cfos_python" cfos.py run build/cpu-a.elf --output-bytes 64 --output build/a.bin
"$cfos_python" cfos.py run build/cpu-b.elf --output-bytes 64 --output build/b.bin
"$cfos_python" cfos.py run build/cpu-a.elf --output-bytes 64 --output build/a-again.bin
od -An -tx8 -w32 build/a.bin build/b.bin build/a-again.bin
```

The example sizes above are for the current two-hart board. Allow 32 bytes
per participating hart. Each row is signature, hart ID, BSS counter (1), and
the first input byte (0 when no input file is supplied). Expect signatures
`aaaaaaaa`, `bbbbbbbb`, `aaaaaaaa` across the three rounds.

`run` uses all online harts by default. `--harts N` selects the first N.
`--input FILE` copies a binary into the experiment's memory, and
`--output-bytes N --output FILE` collects a binary. An experiment without host
buffers can omit those options. Use `--stack-bytes` to size each experiment
stack. `run --dry-run` validates the ELF and plans resources without opening
the card. Use `--harts` with it to check the intended number of stacks.

`--device /dev/xdma1` and `--timeout 60` are global options placed before
the subcommand. Only one Host process may submit or collect on a card
at a time. Use `status` from another shell to inspect progress. If the Host
stops waiting, `"$cfos_python" cfos.py collect RUN_ID --output build/result.bin`
can resume waiting and recover the result in the same board session. The
result remains available until the next staging operation begins. Run IDs
restart after a new board boot. Add `collect --session ID` to guard against
collecting a reused run ID after a reset.

## Write an experiment

Implement `int cfos_entry(const struct cfos_args *args)` using
`include/cfos.h`, link with `sdk/entry.S` and `sdk/linker.ld`, and reuse the
flags in `sdk/flags.mk`. See the `cpu-a.elf` rule and `examples/cpu.c`.
A standalone experiment can use the generic build target.

```sh
make app APP_SRCS='/path/experiment.c /path/helpers.c' APP_ELF=build/my-experiment.elf
```

Use `APP_FLAGS` for experiment-specific compiler options and `APP_LIBS` for
extra libraries. The SDK produces a fixed-address, freestanding RV64 LP64 ELF and emits the
required CFOS ABI note. The shim arranges the experiment's `gp` and the runtime
supplies a separate stack for each participating hart. Use `args->rank`
to divide work and to assign disjoint output records. Synchronization inside
an experiment is the experiment's responsibility.

The Host reloads each `PT_LOAD` including BSS on every run and zeroes the
allocated output and stack ranges. Memory outside those allocations retains
its contents. `memory_base` and `memory_end` describe the entire experiment
window, including the ELF, the stacks and I/O buffers. Use ELF-defined
buffers for scratch that must be reserved or zeroed on every run.

Return 0 on success or another ordinary code for a clean experiment
failure. All hart return codes are reported on the Host. Before returning,
drain any outstanding device transfers and leave devices in a usable state.
Use `CFOS_EXIT_DIRTY` if safe cleanup cannot be completed. Traps and dirty
exits quarantine the session. A stalled hart also prevents reuse of the
experiment memory. In those cases restore the board before running again.
The runtime is designed for trusted M-mode experiments that preserve its
interrupt/trap environment and use a normal return. Keep interrupts disabled
and leave `mtvec` and `mscratch` intact.

All image and descriptor writes complete before the Host publishes the
request sequence. Every participating hart performs `fence.i` before jumping
to the image. Hart 0 publishes completion after all online harts have
acknowledged the round, including harts that skipped the experiment. This
allows the Host to reuse the same addresses without one hart still using the
old descriptor. A Host timeout leaves the request intact.

## Interactive experiments

Build the SDK echo example with `make examples`. The new runtime advertises a
separately versioned console channel while retaining the batch ELF ABI.
`cfos.py console build/console.elf` starts one application hart and keeps
the same experiment active across multiple terminal reads and writes.
Use `--dry-run` to validate the ELF, stack and both HBM buffers offline.

Applications call `cfos_read(buffer, capacity)` and `cfos_write(buffer, size)`.
Positive results give the number of bytes transferred. Read returns zero on
EOF, which a terminal sends with Ctrl-D. Negative results indicate errors.
Applications may either return from `cfos_entry` or call `cfos_exit(status)`.
Console I/O is available to rank 0 of a one-hart interactive experiment.
The runtime saves the trap registers on a separate portion of each hart's
resident stack and resumes the application after a successful read or write.
Actual faults and dirty exits retain the session quarantine behavior.

The Host holds the board lock for the complete interactive run. CFOS publishes
each I/O request in BRAM and exchanges bytes through HBM buffers allocated
outside the ELF and stack. The Host acknowledges each request after finishing
its transfer. An interrupted or timed-out Host may leave a run pending.
Subsequent submissions still require a completed run.

To test without an FPGA, set `CFOS_QEMU` to a RISC-V system QEMU with shared guest
RAM support and run `make check PYTHON=.venv/bin/python`. The interactive test
checks repeated reads and writes, partial consumption, EOF, normal exit and a
batch application immediately afterward in the same virtual session. The tests
also run the existing multi-hart and fault-isolation cases.

## VCU128 memory layout

`profiles/vcu128.json` is the default for the 8 GiB HBM window with SRAM-resident CFOS.

| Range (end exclusive) | Purpose |
|---|---|
| `0x08000000..0x08008000` | CFOS firmware and data |
| `0x08008000..0x0800a000` | Host mailbox and hart status |
| `0x0800a000..0x0801a000` | Sixteen 4 KiB resident stacks |
| `0x0801a000..0x08020000` | SRAM headroom |
| `0x200000000..0x400000000` | Full 8 GiB HBM experiment window |

For the previous SRAM-resident bitstream with a 256 MiB HBM window, build with
`make PROFILE=profiles/vcu128-bram-256m.json BUILD=build/bram-256m all examples`.
Pass `--profile profiles/vcu128-bram-256m.json` before each Host subcommand and
pass `build/bram-256m/cfos.elf` explicitly to `boot`.

For the earlier HBM-resident bitstream, build with
`make PROFILE=profiles/vcu128-hbm.json BUILD=build/hbm all examples`.
Pass `--profile profiles/vcu128-hbm.json` before the Host subcommand and
use `build/hbm/cfos.elf` with `boot` and the ELF files under `build/hbm/`
with `run`.

## Verification

`make check PYTHON=.venv/bin/python` builds the artifacts and tests ELF
validation and platform layout. Setting `CFOS_QEMU=/path/to/qemu-system-riscv64` also uses a
QEMU version supporting the virt machine's shared RAM backend for end-to-end
tests with two and four harts. These tests use `riscv64-unknown-elf-gdb`
(set `CFOS_GDB` to override) to replace instructions through the emulator. This exercises the Host protocol and the real
RISC-V binaries over simulated RAM. Use the board sequence above to verify
the real XDMA and Rocket instruction/data-coherence path.
