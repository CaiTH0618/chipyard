General Rules:
- Use clear, natural language in all user-facing communication. Avoid unnecessary acronyms, jargon, and overly compressed phrasing. Explain unfamiliar technical terms when necessary. Preserve full technical precision, reasoning depth, and implementation rigor. Simplify communication, not reasoning.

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

CNPU Development
- For general CNPU work, start with [the hardware overview](generators/cnpu/README.md) and [CNPUParams](generators/cnpu/src/main/scala/cnpu/CNPUParams.scala). Check [the ISA](generators/cnpu/ISA.md) and [context MMIO](generators/cnpu/software/context-mmio.md) when changing software-visible behavior.
- Work on the affected module in `generators/cnpu/src/main/scala/cnpu/` and start validation with its tests in `generators/cnpu/src/test/scala/cnpu/`. For example, run `make -C sims/verilator launch-sbt SBT_COMMAND='cnpu/testOnly cnpu.MXUSpec'` for the MXU. Use `SBT_COMMAND='cnpu/test'` for the full CNPU suite.
- For SoC integration, choose an instance from [CNPUConfigs.scala](generators/chipyard/src/main/scala/config/CNPUConfigs.scala) that exercises the change. Preserve the generator's supported parameter range. Treat the VCU128 core count, memory sizes and bus width as properties of that instance.
- For inference software, see [the software guide](software/cnpu_software/README.md). Its current compiler target and resident service assume a four-core system. Scope those assumptions to that software.
- For FPGA-level validation, read `CHIPYARD_TO_FPGA.md` for workflow for RTL import, Vivado builds, FPGA programming, PCIe recovery, customized software and CFOS.
