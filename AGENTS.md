Project Introduction
- This is a customized Chipyard project.
- Customized modules are at local branch `npu/*` and remote branch `origin/npu/*`.
- Customization involves: 
  - `.`
  - `./generators/rocket-chip`
  - `./generators/gemmini`
  - `./generators/gemmini/software/gemmini-rocc-tests`
  - `./generators/activespm`
  - `./generators/cnpu`
  - `./sims/firesim`

Project Usage
- Run `source env.sh && source scripts/chipyard-build-resources.sh` to enter the Chipyard environment.
- For FPGA-level validation, read `CHIPYARD_TO_FPGA.md` for workflow for RTL import, Vivado builds, FPGA programming, PCIe recovery, customized software and CFOS.
