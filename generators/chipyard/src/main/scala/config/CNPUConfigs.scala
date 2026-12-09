package chipyard

import cnpu.{CNPUAddressRange, CNPUParams, SharedSPMConfig, WithCNPU}
import freechips.rocketchip.subsystem.WithoutTLMonitors
import org.chipsalliance.cde.config.Config
import freechips.rocketchip.subsystem.{ExtMem, MBUS}
import testchipip.boot.WithCustomBootPinAltAddr
import testchipip.soc.BankedScratchpadKey

private object VCU128CFOSMemory {
  val base = BigInt(0x08000000)
  val size = BigInt(128 * 1024)
}

private class WithVCU128CFOSMemory extends Config((site, here, up) => {
  case BankedScratchpadKey =>
    val scratchpads = up(BankedScratchpadKey, site)
    def isCFOSMemory(p: testchipip.soc.BankedScratchpadParams): Boolean =
      p.busWhere == MBUS && p.base == VCU128CFOSMemory.base
    require(scratchpads.count(isCFOSMemory) == 1, "VCU128 requires one CFOS scratchpad")
    scratchpads.map(p => if (isCFOSMemory(p)) p.copy(size = VCU128CFOSMemory.size) else p)
})

private object VCU128HBM {
  val base = BigInt("200000000", 16)
  val size = BigInt("200000000", 16)
}

private class WithVCU128HBM extends Config((site, here, up) => {
  case ExtMem => up(ExtMem, site).map(port =>
    port.copy(master = port.master.copy(base = VCU128HBM.base, size = VCU128HBM.size)))
})

private object CNPUConfigParams {
  val scaffold = CNPUParams(baseAddress = 0x10060000L, nCores = 2)
  val sharedSPM = scaffold.copy(sharedSPM = Some(SharedSPMConfig(
    baseAddress = 0x30000000L,
    capacityBytes = 16 * 1024,
    externalMemory = Seq(CNPUAddressRange(0x80000000L, 0x10000000L)),
    nDMA = 2)))
  val vcu128SharedSPM = sharedSPM.copy(sharedSPM = sharedSPM.sharedSPM.map(_.copy(
    externalMemory = Seq(CNPUAddressRange(VCU128HBM.base.toLong, VCU128HBM.size.toLong)))))
}

/** One Rocket hart with two CNPU cores for MMIO integration testing. */
class CNPUScaffoldRocketConfig extends Config(
  new WithoutTLMonitors ++
  new WithCNPU(CNPUConfigParams.scaffold) ++
  new RocketConfig)

/** Two cores, two SharedSPM slices, and two external DMA clients for group testing. */
class CNPUSharedSPMRocketConfig extends Config(
  new WithoutTLMonitors ++
  new WithCNPU(CNPUConfigParams.sharedSPM) ++
  new RocketConfig)

/** Two Rocket harts and two CNPU cores with a host-facing AXI4 port. */
class VCU128DualRocketCNPUConfig extends Config(
  new WithVCU128HBM ++
  new WithVCU128CFOSMemory ++
  new WithCustomBootPinAltAddr(VCU128CFOSMemory.base) ++
  new WithoutTLMonitors ++
  new chipyard.iobinders.WithL2FBusAXI4Punchthrough ++
  new freechips.rocketchip.subsystem.WithDefaultSlavePort ++
  new WithCNPU(CNPUConfigParams.scaffold) ++
  new DualRocketConfig)

/** Two Rocket harts and two CNPU cores with SharedSPM and a host-facing AXI4 port. */
class VCU128DualRocketCNPUSharedSPMConfig extends Config(
  new WithVCU128HBM ++
  new WithVCU128CFOSMemory ++
  new WithCustomBootPinAltAddr(VCU128CFOSMemory.base) ++
  new WithoutTLMonitors ++
  new chipyard.iobinders.WithL2FBusAXI4Punchthrough ++
  new freechips.rocketchip.subsystem.WithDefaultSlavePort ++
  new WithCNPU(CNPUConfigParams.vcu128SharedSPM) ++
  new DualRocketConfig)

/** Four CNPU cores, two independent contexts, and eight SharedSPM slices on a 256-bit memory path. */
class VCU128QuadCNPUSharedSPMConfig extends Config(
  new chipyard.harness.WithSimAXIMem ++
  new Config((site, here, up) => {
    case freechips.rocketchip.subsystem.MemoryBusKey =>
      up(freechips.rocketchip.subsystem.MemoryBusKey, site).copy(beatBytes = 32)
    case ExtMem => up(ExtMem, site).map(port =>
      port.copy(master = port.master.copy(beatBytes = 32)))
  }) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new WithCNPU(CNPUConfigParams.vcu128SharedSPM.copy(
    nCores = 4,
    nContexts = 2,
    mmioBytes = 0x8000,
    spad = cnpu.ScratchpadParams(capacityBytes = 512 * 1024, nBanks = 16, bankWordBytes = 16),
    mxu = cnpu.MXUConfig(m = 4, n = 8, k = 4,
      aReadBeatBytes = Some(32), bReadBeatBytes = Some(64),
      cReadBeatBytes = Some(16), cWriteBeatBytes = Some(16)),
    vpu = cnpu.VPUConfig(readBeatBytes = Some(32), writeBeatBytes = Some(32), regBeatBytes = 32,
      fp16AddLanes = 16, fp32AddLanes = 8, wideningAddLanes = 8,
      fp16MulLanes = 16, fp32MulLanes = 8, fp16CompareLanes = 16, fp32CompareLanes = 8,
      convertLanes = 8, lutLanes = 16, rowBufferBytes = 4096),
    dma = cnpu.DMAConfig(spadBeatBytes = Some(32)),
    sharedSPM = CNPUConfigParams.vcu128SharedSPM.sharedSPM.map(_.copy(
      capacityBytes = 4 * 1024 * 1024, nSlices = 8, beatBytes = 32)))) ++
  new VCU128DualRocketCNPUSharedSPMConfig)
