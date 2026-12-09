package chipyard

import cnpu.CNPUKey
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}

object CNPUSoftwareTarget {
  def main(args: Array[String]): Unit = {
    require(args.length <= 1, "expected at most one output JSON path")
    val outputPath = args.headOption.orElse(sys.env.get("CNPU_TARGET_OUTPUT"))
      .getOrElse(throw new IllegalArgumentException("set CNPU_TARGET_OUTPUT or pass the output JSON path"))
    val config = new VCU128QuadCNPUSharedSPMConfig
    val p = config(CNPUKey).get
    val bank = p.spad.bankWordBytes
    val mxu = p.mxu
    val vpu = p.vpu
    val shared = p.sharedSPM.get
    val memory = shared.externalMemory
    require(memory.size == 1)
    val json =
      s"""{
         |  "config": "VCU128QuadCNPUSharedSPMConfig",
         |  "cores": ${p.nCores},
         |  "spad_bytes": ${p.spad.capacityBytes},
         |  "dma_beat": ${p.dma.spadBeatBytes.getOrElse(bank)},
         |  "mxu_shape": [${mxu.m}, ${mxu.n}, ${mxu.k}],
         |  "mxu_beats": [${mxu.aReadBeatBytes.getOrElse(bank)}, ${mxu.bReadBeatBytes.getOrElse(bank)},
         |                ${mxu.cReadBeatBytes.getOrElse(bank)}, ${mxu.cWriteBeatBytes.getOrElse(bank)}],
         |  "vpu_read_beat": ${vpu.readBeatBytes.getOrElse(bank)},
         |  "vpu_write_beat": ${vpu.writeBeatBytes.getOrElse(bank)},
         |  "vpu_regs": ${vpu.nRegs},
         |  "vpu_reg_bytes": ${vpu.regBytes},
         |  "hbm_base": ${memory.head.base},
         |  "hbm_bytes": ${memory.head.bytes},
         |  "shared_spm_base": ${shared.baseAddress},
         |  "shared_spm_bytes": ${shared.capacityBytes},
         |  "shared_spm_beat": ${shared.beatBytes},
         |  "shared_spm_stripe": ${shared.stripeBytes},
         |  "shared_spm_slices": ${shared.nSlices},
         |  "shared_spm_dmas": ${shared.nDMA},
         |  "global_events": ${shared.eventCount}
         |}
         |""".stripMargin
    val output = Paths.get(outputPath).toAbsolutePath
    Files.createDirectories(output.getParent)
    Files.write(output, json.getBytes(StandardCharsets.UTF_8))
  }
}
