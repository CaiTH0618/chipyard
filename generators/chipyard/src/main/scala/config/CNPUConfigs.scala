package chipyard

import cnpu.{CNPUAddressRange, CNPUParams, SharedSPMConfig, WithCNPU}
import freechips.rocketchip.subsystem.WithoutTLMonitors
import org.chipsalliance.cde.config.Config
import freechips.rocketchip.subsystem.MBUS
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

private object CNPUConfigParams {
  val scaffold = CNPUParams(baseAddress = 0x10060000L, nCores = 2)
  val sharedSPM = scaffold.copy(sharedSPM = Some(SharedSPMConfig(
    baseAddress = 0x30000000L,
    capacityBytes = 16 * 1024,
    externalMemory = Seq(CNPUAddressRange(0x80000000L, 0x10000000L)),
    nDMA = 2)))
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
  new WithVCU128CFOSMemory ++
  new WithCustomBootPinAltAddr(VCU128CFOSMemory.base) ++
  new WithoutTLMonitors ++
  new chipyard.iobinders.WithL2FBusAXI4Punchthrough ++
  new freechips.rocketchip.subsystem.WithDefaultSlavePort ++
  new WithCNPU(CNPUConfigParams.scaffold) ++
  new DualRocketConfig)

/** Two Rocket harts and two CNPU cores with SharedSPM and a host-facing AXI4 port. */
class VCU128DualRocketCNPUSharedSPMConfig extends Config(
  new WithVCU128CFOSMemory ++
  new WithCustomBootPinAltAddr(VCU128CFOSMemory.base) ++
  new WithoutTLMonitors ++
  new chipyard.iobinders.WithL2FBusAXI4Punchthrough ++
  new freechips.rocketchip.subsystem.WithDefaultSlavePort ++
  new WithCNPU(CNPUConfigParams.sharedSPM) ++
  new DualRocketConfig)
