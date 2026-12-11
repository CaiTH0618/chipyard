package chipyard

import chisel3._
import chiseltest._
import chiseltest.simulator.VerilatorBackendAnnotation
import firrtl2.options.TargetDirAnnotation
import freechips.rocketchip.amba.axi4._
import freechips.rocketchip.diplomacy.{AddressSet, TransferSizes}
import freechips.rocketchip.prci.{ClockSourceNode, ClockSourceParameters}
import freechips.rocketchip.subsystem.{MemBWController, MemBWLimiter}
import freechips.rocketchip.tilelink._
import org.chipsalliance.cde.config.Parameters
import org.chipsalliance.diplomacy.lazymodule.{LazyModule, LazyModuleImp}
import org.scalatest.flatspec.AnyFlatSpec

private class MemBWControlHarness(implicit p: Parameters) extends LazyModule {
  private val controller = LazyModule(new MemBWController(0x10068000L, controlBeatBytes = 8))
  private val csrClient = TLClientNode(Seq(TLMasterPortParameters.v1(Seq(TLMasterParameters.v1("test")))))
  private val clockSource = ClockSourceNode(Seq(ClockSourceParameters()))
  private val axiMaster = AXI4MasterNode(Seq(AXI4MasterPortParameters(Seq(AXI4MasterParameters("test")))))
  private val axiMemory = AXI4SlaveNode(Seq(AXI4SlavePortParameters(Seq(AXI4SlaveParameters(
    address = Seq(AddressSet(0, 4095)),
    supportsRead = TransferSizes(1, 64),
    supportsWrite = TransferSizes(1, 64))), beatBytes = 32)))
  controller.controlNode := csrClient
  controller.clockNode := clockSource
  axiMemory := controller.axiNode := axiMaster

  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    clockSource.out.head._1.clock := clock
    clockSource.out.head._1.reset := reset
    val (bus, edge) = csrClient.out.head
    val csr = IO(Flipped(new TLBundle(edge.bundle)))
    val traffic = IO(Input(Bool()))
    val readValid = IO(Output(Bool()))
    val writeValid = IO(Output(Bool()))
    bus <> csr

    val master = axiMaster.out.head._1
    val memory = axiMemory.in.head._1
    master.ar.valid := false.B
    master.ar.bits := 0.U.asTypeOf(master.ar.bits)
    master.aw.valid := false.B
    master.aw.bits := 0.U.asTypeOf(master.aw.bits)
    master.w.valid := traffic
    master.w.bits := 0.U.asTypeOf(master.w.bits)
    master.r.ready := true.B
    master.b.ready := true.B
    memory.ar.ready := true.B
    memory.aw.ready := true.B
    memory.w.ready := true.B
    memory.r.valid := traffic
    memory.r.bits := 0.U.asTypeOf(memory.r.bits)
    memory.b.valid := false.B
    memory.b.bits := 0.U.asTypeOf(memory.b.bits)
    readValid := master.r.valid
    writeValid := memory.w.valid
  }
}

class MemBWControllerSpec extends AnyFlatSpec with ChiselScalatestTester {
  private def simulate(name: String)(run: MemBWLimiter => Unit): Unit =
    test(new MemBWLimiter(AXI4BundleParameters(34, 256, 4))).withAnnotations(Seq(
      VerilatorBackendAnnotation,
      TargetDirAnnotation(s"generators/chipyard/target/chiseltest/membw-$name"))) { dut =>
      dut.io.configure.valid.poke(false.B)
      dut.io.finish.poke(false.B)
      dut.io.in.aw.valid.poke(false.B)
      dut.io.in.ar.valid.poke(false.B)
      dut.io.in.w.valid.poke(false.B)
      dut.io.in.b.ready.poke(true.B)
      dut.io.in.r.ready.poke(true.B)
      dut.io.out.aw.ready.poke(true.B)
      dut.io.out.ar.ready.poke(true.B)
      dut.io.out.w.ready.poke(true.B)
      dut.io.out.b.valid.poke(false.B)
      dut.io.out.r.valid.poke(false.B)
      dut.clock.setTimeout(0)
      run(dut)
    }

  private def configure(dut: MemBWLimiter, rate: Int): Unit = {
    dut.io.configure.bits.poke(rate.U)
    dut.io.configure.valid.poke(true.B)
    dut.clock.step()
    dut.io.configure.valid.poke(false.B)
    dut.io.rate.expect(rate.U)
  }

  private def finish(dut: MemBWLimiter): Unit = {
    dut.io.finish.poke(true.B)
    dut.clock.step()
    dut.io.finish.poke(false.B)
    dut.io.rate.expect(0.U)
  }

  "MemBWController" should "enforce an integer sustained cap for reads, writes and mixed traffic" in {
    simulate("rates") { dut =>
      val scenarios = Seq(
        (6400, true, false, 6400, 0, 800, 0),
        (6400, false, true, 0, 6400, 0, 800),
        (6400, true, true, 3200, 3200, 900, 900),
        (5000, true, true, 2496, 2496, 922, 922),
        (64000, true, true, 32000, 32000, 0, 0),
        (0, true, true, 32000, 32000, 0, 0))
      for ((rate, read, write, readBytes, writeBytes, readLimited, writeLimited) <- scenarios) {
        dut.io.out.r.valid.poke(false.B)
        dut.io.in.w.valid.poke(false.B)
        configure(dut, rate)
        dut.io.out.r.valid.poke(read.B)
        dut.io.in.w.valid.poke(write.B)
        dut.clock.step(1000)
        finish(dut)
        dut.io.snapshot.cycles.expect(1000.U)
        dut.io.snapshot.readBytes.expect(readBytes.U)
        dut.io.snapshot.writeBytes.expect(writeBytes.U)
        dut.io.snapshot.readLimitedCycles.expect(readLimited.U)
        dut.io.snapshot.writeLimitedCycles.expect(writeLimited.U)
      }
    }
  }

  it should "preserve both data channels across backpressure and a rate change" in {
    simulate("backpressure") { dut =>
      dut.io.rate.expect(0.U)
      // Both channels pass immediately after reset.
      dut.io.out.r.valid.poke(true.B)
      dut.io.in.w.valid.poke(true.B)
      dut.io.in.r.valid.expect(true.B)
      dut.io.out.w.valid.expect(true.B)
      dut.io.out.r.valid.poke(false.B)
      dut.io.in.w.valid.poke(false.B)

      configure(dut, 6400)
      dut.io.in.r.ready.poke(false.B)
      dut.io.out.w.ready.poke(false.B)
      dut.io.out.r.bits.data.poke(0x1234.U)
      dut.io.out.r.bits.id.poke(3.U)
      dut.io.out.r.bits.last.poke(true.B)
      dut.io.in.w.bits.data.poke(0x5678.U)
      dut.io.in.w.bits.strb.poke(0x12345678.U)
      dut.io.in.w.bits.last.poke(true.B)
      dut.io.out.r.valid.poke(true.B)
      dut.io.in.w.valid.poke(true.B)
      dut.clock.step(4)
      dut.io.in.r.valid.expect(true.B)
      dut.io.out.w.valid.expect(false.B)
      dut.clock.step()
      dut.io.out.r.valid.poke(false.B)
      dut.clock.step(5)
      dut.io.out.w.valid.expect(true.B)
      dut.io.in.w.valid.poke(false.B)

      configure(dut, 3200)
      dut.io.out.r.bits.data.poke(0xABCD.U)
      dut.io.in.w.bits.data.poke(0xDCBA.U)
      dut.clock.step(2)
      dut.io.in.r.valid.expect(true.B)
      dut.io.in.r.bits.data.expect(0x1234.U)
      dut.io.in.r.bits.id.expect(3.U)
      dut.io.in.r.bits.last.expect(true.B)
      dut.io.out.w.valid.expect(true.B)
      dut.io.out.w.bits.data.expect(0x5678.U)
      dut.io.out.w.bits.strb.expect(0x12345678.U)
      dut.io.out.w.bits.last.expect(true.B)
      dut.io.in.r.ready.poke(true.B)
      dut.io.out.w.ready.poke(true.B)
      dut.clock.step()
      dut.io.in.r.valid.expect(false.B)
      dut.io.out.w.valid.expect(false.B)
      finish(dut)
      dut.io.snapshot.readBytes.expect(32.U)
      dut.io.snapshot.writeBytes.expect(32.U)
    }
  }

  it should "enforce the shared budget and check throughput across AXI burst workloads" in {
    simulate("burst-traffic") { dut =>
      import MemBWTraffic._

      val rates = Seq(0, 64000, 32000, 16000, 6400, 5000, 3200, 800, 200)
      val measurementCycles = 6000
      for (workload <- workloads) {
        var bypassBytes = 0L
        for (rate <- rates) {
          configure(dut, rate)
          val traffic = new Driver(dut, workload, rate)
          for (_ <- 0 until measurementCycles) traffic.step(offerRequests = true)
          val readBytes = traffic.readBytes
          val writeBytes = traffic.writeBytes
          val bytes = readBytes + writeBytes
          if (rate == 0) bypassBytes = bytes
          val reference = if (rate == 0) bypassBytes else math.min(bypassBytes, rate.toLong * measurementCycles / 1000)
          val efficiency = bytes.toDouble / reference
          println(f"MemBW ${workload.name}%-23s rate=$rate%5d " +
            f"R=${readBytes * 1000.0 / measurementCycles}%7.1f W=${writeBytes * 1000.0 / measurementCycles}%7.1f " +
            f"payload=${(readBytes + traffic.writePayloadBytes) * 1000.0 / measurementCycles}%7.1f " +
            f"reference=${reference * 1000.0 / measurementCycles}%7.1f efficiency=${efficiency * 100}%5.1f%% " +
            s"peak in flight R/W=${traffic.peakReads}/${traffic.peakWrites}")
          assert(efficiency >= workload.minimumEfficiency,
            f"${workload.name} at $rate B/kcycle used ${efficiency * 100}%.1f%% of min(bypass, cap)")
          if (workload.readPeriod > 0) assert(readBytes > 0)
          if (workload.writePeriod > 0) assert(writeBytes > 0)
          if (rate == 0 && workload.window > 1) {
            if (workload.readPeriod > 0 && workload.checkConcurrency) assert(traffic.peakReads > 1)
            if (workload.writePeriod > 0 && workload.checkConcurrency) assert(traffic.peakWrites > 1)
          }

          val drainDeadline = traffic.cycles + 30000
          while (!traffic.drained && traffic.cycles < drainDeadline) traffic.step(offerRequests = false)
          assert(traffic.drained, s"${workload.name} at $rate B/kcycle failed to drain")
          traffic.stop()
          finish(dut)
          dut.io.snapshot.cycles.expect(traffic.cycles.U)
          dut.io.snapshot.readBytes.expect(traffic.readBytes.U)
          dut.io.snapshot.writeBytes.expect(traffic.writeBytes.U)
        }
      }
    }
  }

  it should "configure, snapshot and restore bypass through the 32-bit MMIO words" in {
    implicit val p: Parameters = Parameters.empty
    test(LazyModule.synchronized { LazyModule(new MemBWControlHarness).module }).withAnnotations(Seq(
      VerilatorBackendAnnotation,
      TargetDirAnnotation("generators/chipyard/target/chiseltest/membw-mmio"))) { dut =>
      val csr = dut.csr
      csr.a.valid.poke(false.B)
      csr.d.ready.poke(true.B)
      dut.traffic.poke(false.B)
      dut.clock.setTimeout(0)
      def access(offset: Int, data: Option[Int] = None): BigInt = {
        val lane = offset % 8
        csr.a.bits.address.poke((0x10068000L + offset).U)
        csr.a.bits.opcode.poke(data.fold(TLMessages.Get)(_ => TLMessages.PutFullData))
        csr.a.bits.param.poke(0.U)
        csr.a.bits.size.poke(2.U)
        csr.a.bits.source.poke(0.U)
        csr.a.bits.mask.poke((15 << lane).U)
        csr.a.bits.data.poke((BigInt(data.getOrElse(0)) << (8 * lane)).U)
        csr.a.bits.corrupt.poke(false.B)
        csr.a.valid.poke(true.B)
        csr.a.ready.expect(true.B)
        csr.d.valid.expect(true.B)
        csr.d.bits.denied.expect(false.B)
        val value = (csr.d.bits.data.peek().litValue >> (8 * lane)) & 0xffffffffL
        dut.clock.step()
        csr.a.valid.poke(false.B)
        value
      }
      assert(access(0) == 0x4d425731)
      assert(access(4) == 64000)
      assert(access(8) == 0)
      access(8, Some(6400))
      dut.traffic.poke(true.B)
      dut.clock.step(1000)
      dut.traffic.poke(false.B)
      access(12, Some(1))
      assert(access(8) == 0)
      assert(access(0x10) == 1000)
      assert(access(0x14) == 0)
      assert(access(0x18) == 3200)
      assert(access(0x20) == 3200)
      assert(access(0x28) == 900)
      assert(access(0x30) == 900)
      dut.traffic.poke(true.B)
      dut.readValid.expect(true.B)
      dut.writeValid.expect(true.B)
      dut.clock.step(10)
      assert(access(0x18) == 3200)
      assert(access(0x20) == 3200)
    }
  }
}
