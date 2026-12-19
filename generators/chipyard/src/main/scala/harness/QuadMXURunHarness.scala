package chipyard.harness

import java.nio.{ByteBuffer, ByteOrder}

import chisel3._
import chisel3.util.{HasBlackBoxInline, log2Ceil, log2Up}
import chipyard.iobinders.{AXI4InPort, AXI4MemPort}
import cnpu.{CNPUContract, CNPUKey, CNPUParams}
import freechips.rocketchip.amba.axi4.{AXI4Bundle, AXI4BundleParameters}
import freechips.rocketchip.system.SimAXIMem
import org.chipsalliance.diplomacy.lazymodule.LazyModule
import org.chipsalliance.cde.config.Parameters

/** Drives the deployed Quad configuration through its host AXI port. */
class QuadMXURunHarness(implicit parameters: Parameters)
    extends TestHarness()(new WithQuadMXURunDriver ++ new WithQuadReplayMemory ++ parameters)

private class WithQuadReplayMemory extends HarnessBinder({
  case (th: TestHarness, port: AXI4MemPort, chipId: Int) if chipId == 0 =>
    // Timed fixtures address the first 2 GiB. Keep the same AXI memory
    // model while allocating only the bank that the trace loader uses.
    val size = port.params.master.size.min(BigInt(2) << 30)
    val mem = LazyModule(new SimAXIMem(port.edge, size = size)(Parameters.empty))
    withClock(port.io.clock) { Module(mem.module) }
    mem.io_axi4.head <> port.io.bits
})

private class WithQuadMXURunDriver extends HarnessBinder({
  case (th: TestHarness, port: AXI4InPort, chipId: Int) if chipId == 0 =>
    withClockAndReset(port.io.clock, th.harnessBinderReset) {
      val driver = Module(new QuadMXURunDriver(port.io.bits.params, th.p(CNPUKey).get))
      port.io.bits <> driver.io.axi
      when (driver.io.done) { th.success := true.B }
    }
})

private class QuadMXURunAccesses(target: CNPUParams) {
  private val hbm = target.sharedSPM.get.externalMemory.head.base.toLong
  private val mmio = target.baseAddress.toLong
  private val windowBase = CNPUContract("CORE_WINDOW_BASE")
  private val windowStride = CNPUContract("CORE_WINDOW_STRIDE")
  private val a = 0
  private val b = 64
  private val c = 128
  private val poison = 0x55aa
  private val dmaBytes = 32
  private val shaped = target.mxu.shaped
  private val coreIds = if (shaped) (0 until 4).toSeq else Seq(0, 3)
  private def contextIndex(i: Int): Int = i % target.nContexts
  private val shapedA = hbm + 0x800
  private val shapedB = hbm + 0x900

  case class Access(address: Long, bytes: Int, value: BigInt, write: Boolean, poll: Boolean = false)

  private def csr(offset: Int, value: Long, write: Boolean = true, poll: Boolean = false): Access =
    Access(mmio + offset, 4, BigInt(value), write, poll)

  private def copyWords(address: Long, data: ByteBuffer): Seq[Access] = {
    require(data.position() % 8 == 0)
    (0 until data.position() by 8).map { offset =>
      Access(address + offset, 8, BigInt(data.getLong(offset)) & ((BigInt(1) << 64) - 1), write = true)
    }
  }

  private def halves(values: Seq[Int]): ByteBuffer = {
    val data = ByteBuffer.allocate(values.size * 2).order(ByteOrder.LITTLE_ENDIAN)
    values.foreach(v => data.putShort(v.toShort))
    data
  }

  private def input(index: Int): Long = hbm + 0x100 + index * 32
  private def output(index: Int): Long = hbm + 0x300 + index * 32
  private def program(index: Int): Long = hbm + 0x1000 + index * 0x200

  private def image(index: Int): ByteBuffer = {
    def inst(op: Int, payload: Long = 0): Long = payload << 8 | op
    def cfg(index: Int, value: Int): Long = inst(CNPUContract("MXU_CFG"), value.toLong << 8 | index)
    def waitEvent(id: Int): Long = inst(0x11, 1L << 24 | id)
    def postEvent(id: Int): Long = inst(0x19, id)
    val (aLocal, bLocal, cLocal) = if (shaped) (0, 0x100, 0x200) else if (index == 0) (a, b, c) else (0x100, 0x200, 0x300)
    val operands = if (shaped) Seq((shapedA, aLocal, 192), (shapedB, bLocal, 192))
      else if (index == 0) Seq((input(index), aLocal, dmaBytes), (hbm + 0x200, bLocal, 64))
      else Seq((hbm + 0x400, aLocal, 96), (hbm + 0x500, bLocal, 192))
    val bind = operands ++ Seq((hbm + 0x280, cLocal, dmaBytes), (output(index), cLocal, dmaBytes))
    val run = inst(CNPUContract(if (shaped) "MXU_RUN_SHAPED" else "MXU_RUN"),
      (aLocal / 2).toLong | (bLocal / 2).toLong << 18 | (cLocal / 2).toLong << 36 |
        (if (shaped) (index % 3).toLong << 54 else 0L))
    val geometry = if (shaped) Seq(cfg(6, 3)) else if (index == 0) Seq(cfg(6, 3), cfg(8, 1), cfg(11, 64))
      else Seq(cfg(6, 1), cfg(8, 129), cfg(11, 192), cfg(12, 0), cfg(13, 0), cfg(14, 32))
    def streams(copy: Int => Long): Seq[Seq[Long]] = Seq(
      Seq(copy(0), copy(1), copy(2), postEvent(0)),
      Seq(waitEvent(0), cfg(1, if (shaped) 2 else 32), cfg(2, if (shaped) 64 else 2),
        cfg(3, 2), cfg(4, if (shaped) 64 else 16), cfg(5, 1 | (5 << 16)),
        cfg(7, 32)) ++ geometry ++ Seq(run, postEvent(1)),
      Seq(inst(0x18, 7)), Seq(waitEvent(1), copy(3)))
    val header = CNPUContract("PROGRAM_HEADER_BYTES")
    val count = 4
    val codeStart = header + CNPUContract("PROGRAM_ENTRY_BYTES") * count
    val descriptorStart = codeStart + 8 * streams(_ => 0L).map(_.size).sum
    val code = streams(i => inst(0x20, descriptorStart + 16 * i))
    val data = ByteBuffer.allocate(descriptorStart + 16 * bind.size).order(ByteOrder.LITTLE_ENDIAN)
    data.putInt(CNPUContract("PROGRAM_MAGIC")).putShort(0.toShort).putShort(count.toShort)
      .putInt(header).putInt((if (shaped) CNPUContract.shapedProgramTag else CNPUContract.programTag).toInt)
    var pc = codeStart
    for ((stream, id) <- code.zipWithIndex) {
      val size = 8 * stream.size
      data.putShort((id + 1).toShort).putShort(0.toShort).putInt(pc).putInt(size).putInt(0)
      pc += size
    }
    code.flatten.foreach(word => data.putLong(word))
    bind.foreach { case (bus, local, bytes) => data.putLong(bus).putInt(local).putInt(bytes) }
    data
  }

  private def context(i: Int, register: String): Int =
    windowBase + target.nCores * windowStride + contextIndex(i) * CNPUContract("CTX_STRIDE") + CNPUContract(register)
  private def setup(i: Int): Seq[Access] = {
    val mask = 1 << coreIds(i)
    val core = windowBase + coreIds(i) * windowStride
    Seq(csr(context(i, "CTX_LEASE_MASK_BASE"), mask), csr(context(i, "CTX_SPM_OFFSET"), contextIndex(i) * 0x40000),
      csr(context(i, "CTX_SPM_BYTES"), 0x40000), csr(context(i, "CTX_EVENT_BASE"), contextIndex(i) * 4), csr(context(i, "CTX_EVENT_COUNT"), 4),
      csr(context(i, "CTX_COMMAND"), CNPUContract("CTX_COMMIT_LEASE")), csr(context(i, "CTX_RESULT"), 0, write = false),
      csr(core + CNPUContract("JOB_BASE_LO_OFFSET"), program(i) & 0xffffffffL), csr(core + CNPUContract("JOB_BASE_HI_OFFSET"), program(i) >>> 32),
      csr(core + CNPUContract("JOB_BYTES_OFFSET"), image(i).position()), csr(context(i, "CTX_RUN_MASK_BASE"), mask), csr(context(i, "CTX_TOKEN"), 16 + i))
  }

  val accesses: Seq[Access] = {
    val a0 = Seq(0x3c00, 0x4000, 0x4200).padTo(16, 0)
    val a1 = Seq.fill(48)(0x4000)
    val dw = Seq.fill(72)(0x3c00).padTo(96, 0)
    val packed = Seq(0x3c00, 0x4000, 0x4200, 0x7e00).flatMap(x => Seq.fill(8)(x))
    val shapedData = halves(Seq(0x3c00, 0x4000, 0x4200).flatMap(value => Seq.fill(32)(value)))
    val shapedPoison = copyWords(hbm + 0x280, halves(Seq.fill(16)(poison)))
    val data = if (shaped) copyWords(shapedA, shapedData) ++ copyWords(shapedB, shapedData) ++ shapedPoison
      else copyWords(input(0), halves(a0)) ++ copyWords(hbm + 0x400, halves(a1)) ++ copyWords(hbm + 0x500, halves(dw)) ++
      copyWords(hbm + 0x200, halves(packed)) ++ copyWords(hbm + 0x280, halves(Seq.fill(16)(poison)))
    val programs = coreIds.indices.flatMap(i => copyWords(program(i), image(i)))
    val outputs = coreIds.indices.flatMap { i =>
      val expected = if (shaped || i == 0) 0x4b00 else 0x4c80
      copyWords(output(i), halves(Seq.fill(5)(expected).padTo(16, poison))).map(_.copy(write = false))
    }
    val tag = CNPUContract.targetTag(target)
    Seq(csr(CNPUContract("CONTRACT_LO_OFFSET"), (tag & 0xffffffffL).toLong, write = false),
      csr(CNPUContract("CONTRACT_HI_OFFSET"), (tag >> 32).toLong, write = false),
      csr(CNPUContract("CORE_COUNT_OFFSET"), target.nCores, write = false),
      csr(CNPUContract("CTX_COUNT_OFFSET"), target.nContexts, write = false)) ++
      data ++ programs ++ coreIds.indices.grouped(target.nContexts).toSeq.flatMap { wave =>
        wave.flatMap(setup) ++
          wave.map(i => csr(context(i, "CTX_COMMAND"), CNPUContract("JOB_START"))) ++
          wave.map(i => csr(context(i, "CTX_ACTIVE_TOKEN"), 16 + i, write = false)) ++
          Seq(csr(CNPUContract("CTX_TERMINAL_MASK_OFFSET"), 3, write = false, poll = true)) ++
          wave.map(i => csr(context(i, "CTX_STATUS"), CNPUContract("JOB_DONE"), write = false)) ++
          wave.flatMap(i => outputs.slice(i * 4, (i + 1) * 4)) ++
          wave.flatMap(i => Seq(csr(context(i, "CTX_COMMAND"), CNPUContract("JOB_ACK")),
            csr(context(i, "CTX_STATUS"), CNPUContract("JOB_IDLE"), write = false)))
      }
  }
}

/** Stream large model fixtures at run time instead of elaborating their contents into RTL.
  * Each binary record contains one flags byte, a big endian 64-bit address, and a 64-bit value.
  */
private class QuadMXURunTrace extends BlackBox with HasBlackBoxInline {
  val io = IO(new Bundle {
    val clock = Input(Clock())
    val advance = Input(Bool())
    val enabled = Output(Bool())
    val done = Output(Bool())
    val address = Output(UInt(64.W))
    val value = Output(UInt(64.W))
    val flags = Output(UInt(8.W))
  })
  // MacroCompiler divides the 256-bit SimAXIMem into 32 byte lanes per address bank.
  // Fixtures fit the first bank. Preload it during reset; use real AXI for all timed traffic.
  private val preloadRam = "$root.TestDriver.testHarness.mem.srams.mem.mem_0_ext"
  private val preloadLanes = (0 until 32).map { lane =>
    s"        $preloadRam.mem_0_$lane.ram[index] = memory_record[${lane * 8} +: 8];"
  }.mkString("\n")
  setInline("QuadMXURunTrace.sv",
    """module QuadMXURunTrace (
      |  input clock, advance,
      |  output bit enabled, done,
      |  output wire [63:0] address, value,
      |  output wire [7:0] flags
      |);
      |  string path, memory_path;
       |  integer image, loaded;
       |  reg [25:0] index;
       |  reg [287:0] memory_record;
       |  bit advance_pending, saw_timed_done;
      |  integer file, count;
      |  reg [135:0] record;
      |  assign {flags, address, value} = record;
      |  initial begin
      |    enabled = $value$plusargs("quad_mxu_trace=%s", path) != 0;
      |    if (enabled) begin
      |      file = $fopen(path, "rb");
      |      if (file == 0) $fatal(1, "Cannot open Quad MXU trace: %s", path);
      |      read_record();
      |    end
      |  end
      |  task automatic read_record;
      |    count = $fread(record, file);
       |    if (count != 17) $fatal(1, "Truncated Quad MXU trace: %s", path);
       |    if (record[135]) begin
       |      if ($fgetc(file) != -1) $fatal(1, "Trailing bytes in Quad MXU trace: %s", path);
       |      // The generated segment trace ends only after the output reads and ACK readback.
       |      if (saw_timed_done) $display("Quad segment output and ACK checks passed");
       |      done = 1;
      |      $fclose(file);
      |    end
      |  endtask
      |  initial begin
      |    if ($value$plusargs("quad_mxu_memory=%s", memory_path)) begin
      |      // Run after the generated SRAM's randomized initialization.
      |      #1;
      |      image = $fopen(memory_path, "rb");
      |      if (image == 0) $fatal(1, "Cannot open Quad MXU memory image: %s", memory_path);
      |      loaded = $fread(memory_record, image);
      |      if (loaded == 0) $fatal(1, "Empty Quad MXU memory image: %s", memory_path);
      |      while (loaded == 36) begin
      |        if (memory_record[287:256] >= 32'd67108864) $fatal(1, "Quad MXU image exceeds first HBM bank");
      |        index = memory_record[281:256];
      |PRELOAD_LANES
      |        loaded = $fread(memory_record, image);
      |      end
      |      if (loaded != 0) $fatal(1, "Truncated Quad MXU memory image: %s", memory_path);
      |      $fclose(image);
      |    end
      |  end
       |  always @(posedge clock) begin
       |    advance_pending <= enabled && advance;
       |    if (enabled && advance && flags[6]) saw_timed_done <= 1;
       |  end
      |  always @(negedge clock)
      |    if (advance_pending) read_record();
      |endmodule
      |""".stripMargin.replace("PRELOAD_LANES", preloadLanes))
}

private class QuadMXURunDriver(params: AXI4BundleParameters, target: CNPUParams) extends Module {
  private val accesses = new QuadMXURunAccesses(target).accesses

  val io = IO(new Bundle {
    val axi = new AXI4Bundle(params)
    val done = Output(Bool())
  })
  private val axi = io.axi
  private val bytes = params.dataBits / 8
  require(bytes >= 8)
  private val pc = RegInit(0.U(log2Up(accesses.length + 1).W))
  private val trace = Module(new QuadMXURunTrace)
  trace.io.clock := clock
  private val flags = trace.io.flags
  private val address = Mux(trace.io.enabled, trace.io.address(params.addrBits - 1, 0),
    VecInit(accesses.map(a => a.address.U(params.addrBits.W)))(pc))
  private val value = Mux(trace.io.enabled, trace.io.value, VecInit(accesses.map(_.value.U(64.W)))(pc))
  private val capture = trace.io.enabled && flags === 7.U
  private val size = Mux(trace.io.enabled, Mux(capture, 3.U, flags(2, 0)), VecInit(accesses.map(a => log2Ceil(a.bytes).U(3.W)))(pc))
  private val write = Mux(trace.io.enabled, flags(3), VecInit(accesses.map(_.write.B))(pc))
  private val poll = Mux(trace.io.enabled, flags(4), VecInit(accesses.map(_.poll.B))(pc))
  private val timedStart = trace.io.enabled && flags(5)
  private val timedDone = trace.io.enabled && flags(6)
  private val awSent = RegInit(false.B)
  private val wSent = RegInit(false.B)
  private val arSent = RegInit(false.B)
  private val lane = address(log2Ceil(bytes) - 1, 0)
  private val shift = lane << 3

  io.done := Mux(trace.io.enabled, trace.io.done, pc === accesses.length.U)
  // The harness reset can outlast the chip's reset. Start AXI only after both end.
  private val active = !reset.asBool && !io.done
  axi.aw.valid := active && write && !awSent
  axi.w.valid := active && write && !wSent
  axi.b.ready := awSent && wSent
  axi.ar.valid := active && !write && !arSent
  axi.r.ready := arSent
  axi.aw.bits := 0.U.asTypeOf(axi.aw.bits)
  axi.aw.bits.addr := address
  axi.aw.bits.size := size
  axi.aw.bits.burst := 1.U
  axi.w.bits := 0.U.asTypeOf(axi.w.bits)
  axi.w.bits.data := value << shift
  axi.w.bits.strb := Mux(size === 2.U, 15.U, 255.U) << lane
  axi.w.bits.last := true.B
  axi.ar.bits := 0.U.asTypeOf(axi.ar.bits)
  axi.ar.bits.addr := address
  axi.ar.bits.size := size
  axi.ar.bits.burst := 1.U

  private val actual = Mux(size === 2.U,
    (axi.r.bits.data >> shift)(31, 0), (axi.r.bits.data >> shift)(63, 0))
  private val advance = axi.b.fire || (axi.r.fire && (!poll || actual === value))
  trace.io.advance := advance
  when (advance && !trace.io.enabled) { pc := pc + 1.U }

  private val stall = RegInit(0.U(15.W))
  when (!active || axi.r.fire || axi.b.fire) { stall := 0.U }
    .otherwise { stall := stall + 1.U }
  assert(stall < 8192.U,
    cf"Quad AXI driver stalled, step ${pc}%d, address 0x${address}%x, aw/w/ar accepted ${awSent}%d/${wSent}%d/${arSent}%d")

  private val cycle = RegInit(0.U(64.W))
  cycle := cycle + 1.U
  private val started = RegInit(0.U(64.W))
  when (timedStart && axi.aw.fire) { started := cycle }

  when (axi.aw.fire) { awSent := true.B }
  when (axi.w.fire) { wSent := true.B }
  when (axi.ar.fire) { arSent := true.B }
  when (axi.b.fire) {
    assert(axi.b.bits.resp === 0.U, "Quad AXI write failed")
    awSent := false.B
    wSent := false.B
  }
  when (axi.r.fire) {
    assert(axi.r.bits.resp === 0.U && axi.r.bits.last, "Quad AXI read failed")
    arSent := false.B
    when (timedDone) {
      assert(actual === 1.U || actual === 2.U, cf"Quad segment did not complete: context status ${actual}%d")
      when (actual === value) { printf(cf"Quad segment cycles (START to DONE poll): ${cycle - started}%d\n") }
    }
    when (capture) { printf(cf"Quad output ${address}%x ${actual}%x\n") }
    assert(capture || poll || actual === value,
      cf"Quad AXI mismatch at address 0x${address}%x, expected 0x${value}%x, got 0x${actual}%x")
  }
}
