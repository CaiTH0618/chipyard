package chipyard

import cnpu.{CNPUAddressRange, CNPUParams, SharedSPMConfig, WithCNPU}
import org.chipsalliance.cde.config.Config

/** One Rocket hart with two CNPU cores for MMIO integration testing. */
class CNPUScaffoldRocketConfig extends Config(
  new WithCNPU(CNPUParams(baseAddress = 0x10060000L, nCores = 2)) ++
  new RocketConfig)

/** Two cores, two SharedSPM slices, and two external DMA clients for group testing. */
class CNPUSharedSPMRocketConfig extends Config(
  new WithCNPU(CNPUParams(baseAddress = 0x10060000L, nCores = 2,
    sharedSPM = Some(SharedSPMConfig(
      baseAddress = 0x30000000L,
      capacityBytes = 16 * 1024,
      externalMemory = Seq(CNPUAddressRange(0x80000000L, 0x10000000L)),
      nDMA = 2)))) ++
  new RocketConfig)
