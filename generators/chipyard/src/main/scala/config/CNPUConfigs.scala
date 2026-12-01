package chipyard

import cnpu.{CNPUAddressRange, CNPUParams, SharedSPMConfig, WithCNPU}
import freechips.rocketchip.subsystem.WithoutTLMonitors
import org.chipsalliance.cde.config.Config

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
  new WithoutTLMonitors ++
  new chipyard.iobinders.WithL2FBusAXI4Punchthrough ++
  new freechips.rocketchip.subsystem.WithDefaultSlavePort ++
  new WithCNPU(CNPUConfigParams.scaffold) ++
  new DualRocketConfig)

/** Two Rocket harts and two CNPU cores with SharedSPM and a host-facing AXI4 port. */
class VCU128DualRocketCNPUSharedSPMConfig extends Config(
  new WithoutTLMonitors ++
  new chipyard.iobinders.WithL2FBusAXI4Punchthrough ++
  new freechips.rocketchip.subsystem.WithDefaultSlavePort ++
  new WithCNPU(CNPUConfigParams.sharedSPM) ++
  new DualRocketConfig)
