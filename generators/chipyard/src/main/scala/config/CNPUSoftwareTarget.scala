package chipyard

import cnpu.{CNPUContract, CNPUKey}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}
import java.nio.file.StandardCopyOption.{ATOMIC_MOVE, REPLACE_EXISTING}

object CNPUSoftwareTarget {
  def main(args: Array[String]): Unit = {
    require(args.length <= 1, "expected at most one output JSON path")
    val outputPath = args.headOption.orElse(sys.env.get("CNPU_TARGET_OUTPUT"))
      .getOrElse(throw new IllegalArgumentException("set CNPU_TARGET_OUTPUT or pass the output JSON path"))
    val name = sys.env.getOrElse("CNPU_CONFIG", "VCU128QuadCNPUSharedSPMConfig")
    val config = name match {
      case "VCU128QuadCNPUSharedSPMConfig" => new VCU128QuadCNPUSharedSPMConfig
      case "QuadShapedCNPUConfig" => new QuadShapedCNPUConfig
      case _ => throw new IllegalArgumentException(s"unsupported CNPU target $name")
    }
    val p = config(CNPUKey).get
    val bank = p.spad.bankWordBytes
    val mxu = p.mxu
    val vpu = p.vpu
    val shared = p.sharedSPM.get
    val memory = shared.externalMemory
    require(memory.size == 1)
    val json =
      s"""{
         |  "config": "$name",
         |  "contract_tag": ${CNPUContract.targetTag(p)},
         |  "program_tag": ${if (mxu.shaped) CNPUContract.shapedProgramTag else CNPUContract.programTag},
         |  "mmio_base": ${p.baseAddress},
         |  "mmio_bytes": ${p.mmioBytes},
         |  "cores": ${p.nCores},
         |  "contexts": ${p.nContexts},
         |  "spad_bytes": ${p.spad.capacityBytes},
         |  "dma_beat": ${p.dma.spadBeatBytes.getOrElse(bank)},
         |  "mxu_shape": [${mxu.m}, ${mxu.n}, ${mxu.k}],
         |  "mxu_beats": [${mxu.aReadBeatBytes.getOrElse(bank)}, ${mxu.bReadBeatBytes.getOrElse(bank)},
         |                ${mxu.cReadBeatBytes.getOrElse(bank)}, ${mxu.cWriteBeatBytes.getOrElse(bank)}],
         |  "vpu_read_beat": ${vpu.readBeatBytes.getOrElse(bank)},
         |  "vpu_write_beat": ${vpu.writeBeatBytes.getOrElse(bank)},
         |  "vpu_regs": ${vpu.nRegs},
         |  "vpu_reg_bytes": ${vpu.regBytes},
         |  "vpu_row_buffer_bytes": ${vpu.rowBufferBytes},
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
    val staged = Files.createTempFile(output.getParent, ".cnpu-target-", ".json")
    try {
      Files.write(staged, json.getBytes(StandardCharsets.UTF_8))
      Files.move(staged, output, ATOMIC_MOVE, REPLACE_EXISTING)
    } finally Files.deleteIfExists(staged)
  }
}
