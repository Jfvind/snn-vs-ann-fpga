import chisel3._
import chisel3.util._
import chiseltest._
import scala.collection.mutable.ArrayBuffer
import common._
import snn._

/** Per-neuron trace entry emitted by SnnCore.debug.trace (shared across #15, #16, #17). */
case class TraceEntry(layer: Int, timestep: Int, neuron: Int, vPost: Int, fired: Boolean)

/** Golden reference output for an SNN inference. */
case class RefResult(
    predClass: Int,
    outCounts: Seq[Int],
    activity: Long,
    inSpikes: Long,
    layerSpikes: Seq[Long],
    traces: Seq[TraceEntry],
    inputSpikesByStep: Seq[Seq[Int]]
)

/** Hardware inference capture from SnnCore. */
case class HwResult(
    predClass: Int,
    outCounts: Seq[Int],
    activity: Long,
    inSpikes: Long,
    layerSpikes: Seq[Long],
    cycles: Long,
    traces: Seq[TraceEntry]
)

/** Protocol-level response decoded from HostProtocol 10-byte packet. */
case class ProtoResponse(
    status: Int,
    predClass: Int,
    protoCycles: Long,
    protoActivity: Long,
    coreCycles: Long,
    inSpikes: Long,
    layerSpikes: Seq[Long]
)

/** Test harness pairing SnnLayer with a 1-cycle-latency SyncRam active-spike buffer. */
class SnnLayerHarness(
    fanIn: Int,
    fanOut: Int,
    weightBits: Int,
    memWidth: Int,
    leakShift: Int,
    threshold: Int,
    resetSubtract: Boolean,
    numPe: Int = 1
) extends Module {
  private val effPe = numPe min fanOut
  private val maxBankWeightDepth = ((fanOut + effPe - 1) / effPe) * fanIn
  val io = IO(new Bundle {
    val start = Input(Bool())
    val firstStep = Input(Bool())
    val numInSpikes = Input(UInt(log2Up(fanIn + 1).W))
    val spikeWr = Flipped(Valid(new MemWrite(fanIn, UInt(log2Up(fanIn).W))))
    val weightWr = Flipped(Valid(new BankedMemWrite(effPe, maxBankWeightDepth, SInt(weightBits.W))))
    val busy = Output(Bool())
    val done = Output(Bool())
    val outSpike = Valid(UInt(log2Up(fanOut).W))
    val synEvents = Output(UInt(32.W))
    val memTrace = Valid(new NeuronTrace(fanOut, memWidth))
  })

  val spikeRam = Module(new SyncRam(fanIn, UInt(log2Up(fanIn).W)))
  val layer = Module(
    new SnnLayer(
      fanIn = fanIn,
      fanOut = fanOut,
      weightBits = weightBits,
      memWidth = memWidth,
      leakShift = leakShift,
      threshold = threshold,
      resetSubtract = resetSubtract,
      numPe = numPe
    )
  )

  spikeRam.io.wr := io.spikeWr
  spikeRam.io.rdAddr := layer.io.inSpikeRdAddr
  spikeRam.io.rdEn := layer.io.inSpikeRdEn
  layer.io.inSpikeRdData := spikeRam.io.rdData

  layer.io.start := io.start
  layer.io.firstStep := io.firstStep
  layer.io.numInSpikes := io.numInSpikes
  layer.io.weightWr := io.weightWr

  io.busy := layer.io.busy
  io.done := layer.io.done
  io.outSpike := layer.io.outSpike
  io.synEvents := layer.io.synEvents
  io.memTrace := layer.io.memTrace
}

/** HostProtocol + SnnCore harness (no UART) for protocol-level integration tests (#15/#16/#17). */
class SnnProtoHarness(
    val cfg: NetConfig,
    weightInitFiles: Seq[Seq[Option[String]]] = Seq.empty,
    thresholds: Seq[Int] = Seq.empty,
    enableWeightWrite: Boolean = true,
    maxEvents: Int = 8192
) extends Module {
  val io = IO(new Bundle {
    val rx = Flipped(Valid(UInt(8.W)))
    val tx = Decoupled(UInt(8.W))
    val weightWr = if (enableWeightWrite) Some(Flipped(Valid(new CoreWeightWrite(cfg)))) else None
    val coreCycles = Output(UInt(32.W))
    val inSpikes = Output(UInt(32.W))
    val layerSpikes = Output(Vec(cfg.numLayers, UInt(32.W)))
  })

  val proto = Module(new HostProtocol(cfg.nIn))
  val accel = Module(
    new SnnCore(
      cfg,
      weightInitFiles = weightInitFiles,
      thresholds = thresholds,
      enableWeightWrite = enableWeightWrite,
      maxEvents = maxEvents
    )
  )

  proto.io.rx := io.rx
  io.tx <> proto.io.tx
  accel.io <> proto.io.accel
  io.weightWr.foreach(wr => accel.weightWr.get := wr)
  io.coreCycles := accel.debug.cycles
  io.inSpikes := accel.debug.inSpikes
  io.layerSpikes := accel.debug.layerSpikes
}

/** Reusable reference model and ChiselTest drivers for SNN specs (#15, #16, #17). */
object SnnTestUtils {

  /** 16-bit right-shifting Fibonacci LFSR step (taps 16, 14, 13, 11) per docs/spec.md. */
  def lfsrStep(s: Int): Int = {
    val fb = (s ^ (s >>> 2) ^ (s >>> 3) ^ (s >>> 5)) & 1
    ((s >>> 1) | (fb << 15)) & 0xffff
  }

  /** Pack a 16-bit AER event word: [15:10] time step (0..63), [9:0] input address (0..1023). */
  def encodeEvent(ts: Int, addr: Int): Int = {
    require(ts >= 0 && ts < 64, s"AER timestep $ts out of 6-bit range")
    require(addr >= 0 && addr < 1024, s"AER address $addr out of 10-bit range")
    ((ts & 0x3f) << 10) | (addr & 0x3ff)
  }

  /** Little-endian 32-bit unsigned integer decoder. */
  def le32(bs: Seq[Int]): Long =
    bs.zipWithIndex.map { case (b, i) => b.toLong << (8 * i) }.sum

  /** Shared multi-layer LIF execution over a pre-scheduled per-timestep list of input spikes. */
  private def refForwardSpikeSchedule(
      cfg: NetConfig,
      inputSpikesByStep: Seq[Seq[Int]],
      weights: Seq[Seq[Seq[Int]]],
      thresholds: Seq[Int]
  ): RefResult = {
    require(inputSpikesByStep.length == cfg.timesteps)
    val mem = Array.tabulate(cfg.numLayers)(l => Array.fill(cfg.fanOut(l))(0))
    val outCounts = Array.fill(cfg.layers.last)(0)
    val layerSpikes = Array.fill(cfg.numLayers)(0L)
    var activity = 0L
    val traces = ArrayBuffer[TraceEntry]()

    for (t <- 0 until cfg.timesteps) {
      var curSpikes: Seq[Int] = inputSpikesByStep(t)
      for (l <- 0 until cfg.numLayers) {
        val nextSpikes = ArrayBuffer[Int]()
        val thr = thresholds(l)
        val minV = -(1L << (cfg.memWidth(l) - 1))
        val maxV = (1L << (cfg.memWidth(l) - 1)) - 1
        def checkRange(x: Long, stage: String): Unit =
          assert(
            x >= minV && x <= maxV,
            s"membrane overflow at l=$l t=$t ($stage): $x not in [$minV, $maxV]"
          )

        for (o <- 0 until cfg.fanOut(l)) {
          val vOld = if (t == 0) 0L else mem(l)(o).toLong
          var v = if (cfg.leakShift == 0) 0L else vOld - (vOld >> cfg.leakShift)
          checkRange(v, s"leak o=$o")
          for (i <- curSpikes) {
            v += weights(l)(o)(i)
            checkRange(v, s"integrate o=$o i=$i")
            activity += 1
          }
          val fired = v >= thr
          val vPost = if (fired) (if (cfg.resetSubtract) v - thr else 0L) else v
          checkRange(vPost, s"post o=$o")
          mem(l)(o) = vPost.toInt
          traces += TraceEntry(l, t, o, vPost.toInt, fired)
          if (fired) {
            nextSpikes += o
            layerSpikes(l) += 1L
            if (l == cfg.numLayers - 1) outCounts(o) += 1
          }
        }
        curSpikes = nextSpikes.toSeq
      }
    }

    val inSpikes = inputSpikesByStep.map(_.length.toLong).sum
    val expectedActivity =
      inSpikes * cfg.fanOut(0) +
        (1 until cfg.numLayers).map(l => layerSpikes(l - 1) * cfg.fanOut(l)).sum
    assert(activity == expectedActivity, s"activity $activity != expected $expectedActivity")
    assert(layerSpikes.last == outCounts.map(_.toLong).sum)

    var bestClass = 0
    var bestCount = outCounts(0)
    for (c <- 1 until outCounts.length) {
      if (outCounts(c) > bestCount) {
        bestCount = outCounts(c)
        bestClass = c
      }
    }
    RefResult(
      predClass = bestClass,
      outCounts = outCounts.toSeq,
      activity = activity,
      inSpikes = inSpikes,
      layerSpikes = layerSpikes.toSeq,
      traces = traces.toSeq,
      inputSpikesByStep = inputSpikesByStep
    )
  }

  /** Bit-exact Scala reference model for LFSR rate-coded image mode (docs/spec.md). */
  def refForward(
      cfg: NetConfig,
      pixels: Seq[Int],
      weights: Seq[Seq[Seq[Int]]],
      thresholds: Seq[Int]
  ): RefResult = {
    var lfsr = cfg.lfsrSeed & 0xffff
    val inputSpikesByStep = ArrayBuffer[Seq[Int]]()
    for (_ <- 0 until cfg.timesteps) {
      val inSpikes = ArrayBuffer[Int]()
      for (p <- 0 until cfg.nIn) {
        if (pixels(p) > (lfsr & 0xff)) inSpikes += p
        lfsr = lfsrStep(lfsr)
      }
      inputSpikesByStep += inSpikes.toSeq
    }
    refForwardSpikeSchedule(cfg, inputSpikesByStep.toSeq, weights, thresholds)
  }

  /** Bit-exact Scala reference model for AER event-driven mode (docs/spec.md).
    * Applies the same buffer-ingestion filtering (ts < timesteps, addr < nIn, maxEvents cap)
    * and per-step spike-buffer capacity guard (< nIn) as SnnCore.
    */
  def refForwardEvents(
      cfg: NetConfig,
      events: Seq[Int],
      weights: Seq[Seq[Seq[Int]]],
      thresholds: Seq[Int],
      maxEvents: Int = 8192
  ): RefResult = {
    val buffered = events.iterator
      .map(w => ((w >>> 10) & 0x3f, w & 0x3ff))
      .filter { case (ts, addr) => ts < cfg.timesteps && addr < cfg.nIn }
      .take(maxEvents)
      .toIndexedSeq

    var ptr = 0
    val inputSpikesByStep = (0 until cfg.timesteps).map { t =>
      val stepSpikes = ArrayBuffer[Int]()
      while (ptr < buffered.length && buffered(ptr)._1 <= t) {
        val (evTs, evAddr) = buffered(ptr)
        if (evTs == t && stepSpikes.length < cfg.nIn) {
          stepSpikes += evAddr
        }
        ptr += 1
      }
      stepSpikes.toSeq
    }
    refForwardSpikeSchedule(cfg, inputSpikesByStep, weights, thresholds)
  }

  def loadWeights(c: SnnCore, cfg: NetConfig, weights: Seq[Seq[Seq[Int]]]): Unit = {
    val wr = c.weightWr.get
    for (l <- 0 until cfg.numLayers) {
      val effPe = cfg.effPe(l)
      for (o <- 0 until cfg.fanOut(l); i <- 0 until cfg.fanIn(l)) {
        wr.valid.poke(true.B)
        wr.bits.layer.poke(l.U)
        wr.bits.bank.poke((o % effPe).U)
        wr.bits.addr.poke(((o / effPe) * cfg.fanIn(l) + i).U)
        wr.bits.data.poke(weights(l)(o)(i).S)
        c.clock.step()
      }
    }
    wr.valid.poke(false.B)
  }

  def loadProtoWeights(c: SnnProtoHarness, weights: Seq[Seq[Seq[Int]]]): Unit = {
    val wr = c.io.weightWr.get
    val cfg = c.cfg
    for (l <- 0 until cfg.numLayers) {
      val effPe = cfg.effPe(l)
      for (o <- 0 until cfg.fanOut(l); i <- 0 until cfg.fanIn(l)) {
        wr.valid.poke(true.B)
        wr.bits.layer.poke(l.U)
        wr.bits.bank.poke((o % effPe).U)
        wr.bits.addr.poke(((o / effPe) * cfg.fanIn(l) + i).U)
        wr.bits.data.poke(weights(l)(o)(i).S)
        c.clock.step()
      }
    }
    wr.valid.poke(false.B)
  }

  def loadPixels(c: SnnCore, pixels: Seq[Int]): Unit = {
    for ((p, idx) <- pixels.zipWithIndex) {
      c.io.pixel.valid.poke(true.B)
      c.io.pixel.bits.addr.poke(idx.U)
      c.io.pixel.bits.data.poke(p.U)
      c.clock.step()
    }
    c.io.pixel.valid.poke(false.B)
  }

  /** Stream 16-bit AER events into SnnCore.io.event, asserting ready on every beat while idle. */
  def loadEvents(c: SnnCore, events: Seq[Int]): Unit = {
    c.io.start.poke(false.B)
    for (ev <- events) {
      c.io.event.valid.poke(true.B)
      c.io.event.bits.poke((ev & 0xffff).U)
      c.io.event.ready.expect(true.B)
      c.clock.step()
    }
    c.io.event.valid.poke(false.B)
  }

  private def recvProtoResponse(
      c: SnnProtoHarness,
      txBackpressure: Boolean,
      maxCycles: Int
  ): ProtoResponse = {
    val resp = ArrayBuffer[Int]()
    var k = 0
    while (resp.length < 10 && k < maxCycles) {
      val ready = if (txBackpressure) (k % 2) == 0 else true
      c.io.tx.ready.poke(ready.B)
      if (ready && c.io.tx.valid.peek().litToBoolean) {
        resp += c.io.tx.bits.peek().litValue.toInt
      }
      c.clock.step()
      k += 1
    }
    c.io.tx.ready.poke(true.B)
    assert(resp.length == 10, s"expected 10 response bytes, got ${resp.length}")
    c.io.tx.valid.expect(false.B)

    ProtoResponse(
      status = resp(0),
      predClass = resp(1),
      protoCycles = le32(resp.slice(2, 6).toSeq),
      protoActivity = le32(resp.slice(6, 10).toSeq),
      coreCycles = c.io.coreCycles.peek().litValue.toLong,
      inSpikes = c.io.inSpikes.peek().litValue.toLong,
      layerSpikes = (0 until c.cfg.numLayers).map(l => c.io.layerSpikes(l).peek().litValue.toLong)
    )
  }

  /** Send command 0x01 + pixels through HostProtocol and decode the 10-byte response. */
  def sendImage(
      c: SnnProtoHarness,
      pixels: Seq[Int],
      txBackpressure: Boolean = true,
      maxCycles: Int = 20000
  ): ProtoResponse = {
    for (b <- (0x01 +: pixels)) {
      c.io.rx.valid.poke(true.B)
      c.io.rx.bits.poke((b & 0xff).U)
      c.clock.step()
    }
    c.io.rx.valid.poke(false.B)
    recvProtoResponse(c, txBackpressure, maxCycles)
  }

  /** Send command 0x02 + u16 count + count x u16 events (little-endian) through HostProtocol. */
  def sendEvents(
      c: SnnProtoHarness,
      events: Seq[Int],
      txBackpressure: Boolean = true,
      maxCycles: Int = 20000
  ): ProtoResponse = {
    val cnt = events.length
    val bytes = ArrayBuffer[Int](0x02, cnt & 0xff, (cnt >>> 8) & 0xff)
    for (ev <- events) {
      bytes += (ev & 0xff)
      bytes += ((ev >>> 8) & 0xff)
    }
    for (b <- bytes) {
      c.io.rx.valid.poke(true.B)
      c.io.rx.bits.poke(b.U)
      c.clock.step()
    }
    c.io.rx.valid.poke(false.B)
    recvProtoResponse(c, txBackpressure, maxCycles)
  }

  /** Run one SnnCore inference with strict busy/done/cycle-count/idle-trace assertions. */
  def runInference(
      c: SnnCore,
      useEvents: Boolean = false,
      maxCycles: Int = 20000
  ): HwResult = {
    c.io.busy.expect(false.B)
    c.io.done.expect(false.B)
    c.debug.trace.valid.expect(false.B)

    val traces = ArrayBuffer[TraceEntry]()
    c.io.useEvents.poke(useEvents.B)
    c.io.start.poke(true.B)
    c.clock.step()
    c.io.start.poke(false.B)

    var k = 0
    while (k < maxCycles) {
      c.io.busy.expect(true.B)
      if (c.debug.trace.valid.peek().litToBoolean) {
        val tb = c.debug.trace.bits
        traces += TraceEntry(
          layer = tb.layer.peek().litValue.toInt,
          timestep = tb.timestep.peek().litValue.toInt,
          neuron = tb.neuron.peek().litValue.toInt,
          vPost = tb.vPost.peek().litValue.toInt,
          fired = tb.fired.peek().litToBoolean
        )
      }
      if (c.io.done.peek().litToBoolean) {
        val pred = c.io.result.peek().litValue.toInt
        val counts = (0 until c.nOut).map(idx => c.debug.outCounts(idx).peek().litValue.toInt)
        val act = c.io.activity.peek().litValue.toLong
        val inSpk = c.debug.inSpikes.peek().litValue.toLong
        val layerSpk = (0 until c.cfg.numLayers).map(l => c.debug.layerSpikes(l).peek().litValue.toLong)
        val cyc = c.debug.cycles.peek().litValue.toLong
        assert(cyc == k + 1L, s"debug.cycles ($cyc) must match wall-clock cycles (${k + 1})")
        c.clock.step()
        c.io.done.expect(false.B)
        c.io.busy.expect(false.B)
        c.debug.trace.valid.expect(false.B)
        return HwResult(pred, counts, act, inSpk, layerSpk, cyc, traces.toSeq)
      }
      c.clock.step()
      k += 1
    }
    throw new AssertionError(s"SnnCore did not assert done within $maxCycles cycles")
  }
}
