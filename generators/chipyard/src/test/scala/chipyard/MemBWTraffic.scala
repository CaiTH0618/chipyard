package chipyard

import chisel3._
import chiseltest._
import freechips.rocketchip.amba.axi4.AXI4BundleA
import freechips.rocketchip.subsystem.MemBWLimiter

import scala.collection.mutable.Queue

private[chipyard] object MemBWTraffic {
  case class Workload(
    name: String,
    readPeriod: Int,
    writePeriod: Int,
    readBeats: Seq[Int],
    writeBeats: Seq[Int],
    minimumEfficiency: Double = 0.95,
    window: Int = 8,
    readLatency: Int = 12,
    phased: Boolean = false,
    stalls: Boolean = false,
    checkConcurrency: Boolean = true)

  val workloads = Seq(
    Workload("saturated-read", 1, 0, Seq(8), Nil),
    Workload("saturated-write", 0, 1, Nil, Seq(8)),
    Workload("saturated-mixed", 1, 1, Seq(8), Seq(8)),
    Workload("mixed-variable-stalls", 1, 1, Seq(1, 2, 8, 4), Seq(8, 2, 1), stalls = true),
    Workload("alternating-read-write", 1, 1, Seq(4, 8), Seq(8, 2), phased = true),
    Workload("periodic-read-heavy", 48, 96, Seq(8, 4), Seq(2), stalls = true, checkConcurrency = false),
    Workload("periodic-write-heavy", 96, 48, Seq(2), Seq(8, 4), stalls = true, checkConcurrency = false),
    Workload("sparse-single-beat", 131, 173, Seq(1), Seq(1), checkConcurrency = false),
    // A dependent burst cannot hide the response latency of the previous burst.
    // Keep a separate regression floor for this workload and report the gap.
    Workload("dependent-read-bursts", 1, 0, Seq(8), Nil, minimumEfficiency = 0.60, window = 1, readLatency = 32))

  private val beatBytes = 32
  private val beatCost = beatBytes * 1000L

  private case class Burst(number: Int, beats: Int, address: Int) {
    def id: Int = number % 16
    def data(beat: Int): BigInt = (BigInt(address + beat * beatBytes) << 208) | BigInt(number * beatBytes + beat)
    def strobe(beat: Int): BigInt = if ((number + beat) % 3 == 0) BigInt("ffff00ff", 16) else BigInt("ffffffff", 16)
  }

  private class Transfer(val burst: Burst, val readyAt: Int = 0) {
    var beat = 0
    def last: Boolean = beat == burst.beats - 1
  }

  final class Driver(dut: MemBWLimiter, workload: Workload, rate: Int) {
    private val in = dut.io.in
    private val out = dut.io.out
    private var pendingRead = Option.empty[Burst]
    private var pendingWrite = Option.empty[Burst]
    private val memoryReads = Queue.empty[Transfer]
    private val expectedReads = Queue.empty[Transfer]
    private val masterWrites = Queue.empty[Transfer]
    private val memoryWrites = Queue.empty[Transfer]
    private val expectedResponses = Queue.empty[Burst]
    private val writeResponses = Queue.empty[Transfer]
    private var presentingRead = false
    private var presentingWrite = false
    private var readNumber = 0
    private var writeNumber = 0
    private var chargedReads = 0L
    private var chargedWrites = 0L
    private var lowestBalance = 0L

    private var cycle = 0
    private var reads = 0L
    private var writes = 0L
    private var writePayload = 0L
    private var maxReads = 0
    private var maxWrites = 0

    def cycles: Int = cycle
    def readBytes: Long = reads
    def writeBytes: Long = writes
    def writePayloadBytes: Long = writePayload
    def peakReads: Int = maxReads
    def peakWrites: Int = maxWrites

    def drained: Boolean = pendingRead.isEmpty && pendingWrite.isEmpty &&
      expectedReads.isEmpty && expectedResponses.isEmpty &&
      memoryReads.isEmpty && masterWrites.isEmpty && memoryWrites.isEmpty && writeResponses.isEmpty

    private def advance(queue: Queue[Transfer]): Unit = {
      val transfer = queue.front
      if (transfer.last) queue.dequeue()
      else transfer.beat += 1
    }

    private def burst(number: Int, lengths: Seq[Int], write: Boolean): Burst = {
      val stride = if (workload.stalls) 73 else 1
      val region = if (write) 0x1000000 else 0
      Burst(number, lengths(number % lengths.size), region + (number * stride % 65536) * 256)
    }

    private def driveAddress(bits: AXI4BundleA, request: Burst): Unit = {
      bits.id.poke(request.id.U)
      bits.addr.poke(request.address.U)
      bits.len.poke((request.beats - 1).U)
      bits.size.poke(5.U)
      bits.burst.poke(1.U)
    }

    private def checkAddress(bits: AXI4BundleA, request: Burst): Unit = {
      bits.id.expect(request.id.U)
      bits.addr.expect(request.address.U)
      bits.len.expect((request.beats - 1).U)
      bits.size.expect(5.U)
      bits.burst.expect(1.U)
    }

    // Each endpoint has its own deterministic stall pattern.
    private def ready(period: Int, blocked: Int, offset: Int): Boolean =
      !workload.stalls || (cycles + offset) % period >= blocked

    def stop(): Unit = {
      in.ar.valid.poke(false.B)
      in.aw.valid.poke(false.B)
      in.w.valid.poke(false.B)
      out.r.valid.poke(false.B)
      out.b.valid.poke(false.B)
    }

    def step(offerRequests: Boolean): Unit = {
      val readPhase = cycles % 384 < 192
      if (offerRequests && pendingRead.isEmpty && expectedReads.size < workload.window &&
        (!workload.phased || readPhase) && workload.readPeriod > 0 && cycles % workload.readPeriod == 0) {
        pendingRead = Some(burst(readNumber, workload.readBeats, write = false))
      }
      if (offerRequests && pendingWrite.isEmpty && expectedResponses.size < workload.window &&
        (!workload.phased || !readPhase) && workload.writePeriod > 0 && (cycles + 7) % workload.writePeriod == 0) {
        pendingWrite = Some(burst(writeNumber, workload.writeBeats, write = true))
      }

      val acceptAr = ready(17, 3, 0)
      val acceptAw = ready(19, 4, 8)
      val acceptW = memoryWrites.nonEmpty && ready(13, 3, 6)
      val acceptR = ready(23, 6, 11)
      val acceptB = ready(11, 2, 9)
      out.ar.ready.poke(acceptAr.B)
      out.aw.ready.poke(acceptAw.B)
      out.w.ready.poke(acceptW.B)
      in.r.ready.poke(acceptR.B)
      in.b.ready.poke(acceptB.B)

      in.ar.valid.poke(pendingRead.nonEmpty.B)
      pendingRead.foreach(driveAddress(in.ar.bits, _))
      in.aw.valid.poke(pendingWrite.nonEmpty.B)
      pendingWrite.foreach(driveAddress(in.aw.bits, _))

      if (masterWrites.nonEmpty && ready(31, 5, 14)) presentingWrite = true
      in.w.valid.poke(presentingWrite.B)
      if (presentingWrite) {
        val transfer = masterWrites.front
        in.w.bits.data.poke(transfer.burst.data(transfer.beat).U)
        in.w.bits.strb.poke(transfer.burst.strobe(transfer.beat).U)
        in.w.bits.last.poke(transfer.last.B)
      }
      if (memoryReads.headOption.exists(_.readyAt <= cycles) && ready(29, 5, 4)) presentingRead = true
      out.r.valid.poke(presentingRead.B)
      if (presentingRead) {
        val transfer = memoryReads.front
        out.r.bits.id.poke(transfer.burst.id.U)
        out.r.bits.data.poke(transfer.burst.data(transfer.beat).U)
        out.r.bits.last.poke(transfer.last.B)
        out.r.bits.resp.poke(0.U)
      }
      val presentingB = writeResponses.headOption.exists(_.readyAt <= cycles)
      out.b.valid.poke(presentingB.B)
      if (presentingB) {
        out.b.bits.id.poke(writeResponses.front.burst.id.U)
        out.b.bits.resp.poke(0.U)
      }

      if (presentingRead && out.r.ready.peekBoolean()) {
        advance(memoryReads)
        presentingRead = false
        chargedReads += 1
      }
      if (presentingWrite && in.w.ready.peekBoolean()) {
        advance(masterWrites)
        presentingWrite = false
        chargedWrites += 1
      }
      if (acceptR && in.r.valid.peekBoolean()) {
        val transfer = expectedReads.front
        in.r.bits.id.expect(transfer.burst.id.U)
        in.r.bits.data.expect(transfer.burst.data(transfer.beat).U)
        in.r.bits.last.expect(transfer.last.B)
        in.r.bits.resp.expect(0.U)
        advance(expectedReads)
        reads += beatBytes
      }
      if (acceptW && out.w.valid.peekBoolean()) {
        val transfer = memoryWrites.front
        val strobe = transfer.burst.strobe(transfer.beat)
        out.w.bits.data.expect(transfer.burst.data(transfer.beat).U)
        out.w.bits.strb.expect(strobe.U)
        out.w.bits.last.expect(transfer.last.B)
        if (transfer.last) writeResponses.enqueue(new Transfer(transfer.burst, cycles + 8))
        advance(memoryWrites)
        writes += beatBytes
        writePayload += strobe.bitCount
      }
      in.b.valid.expect(presentingB.B)
      if (presentingB && acceptB) {
        in.b.bits.id.expect(expectedResponses.dequeue().id.U)
        in.b.bits.resp.expect(0.U)
        writeResponses.dequeue()
      }
      out.ar.valid.expect(pendingRead.nonEmpty.B)
      in.ar.ready.expect(acceptAr.B)
      if (pendingRead.nonEmpty && acceptAr) {
        val request = pendingRead.get
        checkAddress(out.ar.bits, request)
        val jitter = if (workload.stalls) request.number * 7 % 17 else 0
        memoryReads.enqueue(new Transfer(request, cycles + workload.readLatency + jitter))
        expectedReads.enqueue(new Transfer(request))
        pendingRead = None
        readNumber += 1
      }
      out.aw.valid.expect(pendingWrite.nonEmpty.B)
      in.aw.ready.expect(acceptAw.B)
      if (pendingWrite.nonEmpty && acceptAw) {
        val request = pendingWrite.get
        checkAddress(out.aw.bits, request)
        masterWrites.enqueue(new Transfer(request))
        memoryWrites.enqueue(new Transfer(request))
        expectedResponses.enqueue(request)
        pendingWrite = None
        writeNumber += 1
      }

      maxReads = math.max(maxReads, expectedReads.size)
      maxWrites = math.max(maxWrites, expectedResponses.size)
      dut.clock.step()
      cycle += 1
      if (rate > 0) {
        // Check the prefix from configuration and every sub-window with carry-in credit.
        val balance = (chargedReads + chargedWrites) * beatCost - rate.toLong * cycles
        assert(balance <= 0 && balance - lowestBalance <= 2 * beatCost,
          s"${workload.name} at $rate B/kcycle exceeded the budget on cycle $cycles")
        lowestBalance = math.min(lowestBalance, balance)
      }
      val queuedReads = chargedReads - readBytes / beatBytes
      val queuedWrites = chargedWrites - writeBytes / beatBytes
      assert(queuedReads >= 0 && queuedReads <= 1 && queuedWrites >= 0 && queuedWrites <= 1)
      if (drained) assert(queuedReads == 0 && queuedWrites == 0)
    }
  }
}
