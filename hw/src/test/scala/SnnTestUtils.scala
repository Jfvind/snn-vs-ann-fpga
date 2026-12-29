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
    traces: Seq[TraceEntry],
    inputSpikesByStep: Seq[Seq[Int]]
)

/** Hardware inference capture from SnnCore. */
case class HwResult(
    predClass: Int,
    outCounts: Seq[Int],
    activity: Long,
    cycles: Long,
    traces: Seq[TraceEntry]
)

/** Test harness pairing SnnLayer with a 1-cycle-latency SyncRam active-spike buffer. */
class SnnLayerHarness(
    fanIn: Int,
    fanOut: Int,
    weightBits: Int,
    memWidth: Int,
    leakShift: Int,
    threshold: Int,
    resetSubtract: Boolean
) extends Module {
  val io = IO(new Bundle {
    val start = Input(Bool())
    val firstStep = Input(Bool())
    val numInSpikes = Input(UInt(log2Up(fanIn + 1).W))
    val spikeWr = Flipped(Valid(new MemWrite(fanIn, UInt(log2Up(fanIn).W))))
    val weightWr = Flipped(Valid(new MemWrite(fanOut * fanIn, SInt(weightBits.W))))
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
      resetSubtract = resetSubtract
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
    cfg: NetConfig,
    weightInitFiles: Seq[Option[String]] = Seq.empty,
    thresholds: Seq[Int] = Seq.empty,
    enableWeightWrite: Boolean = true
) extends Module {
  val io = IO(new Bundle {
    val rx = Flipped(Valid(UInt(8.W)))
    val tx = Decoupled(UInt(8.W))
    val weightWr = if (enableWeightWrite) Some(Flipped(Valid(new CoreWeightWrite(cfg)))) else None
    val coreCycles = Output(UInt(32.W))
  })

  val proto = Module(new HostProtocol(cfg.nIn))
  val accel = Module(
    new SnnCore(
      cfg,
      weightInitFiles = weightInitFiles,
      thresholds = thresholds,
      enableWeightWrite = enableWeightWrite
    )
  )

  proto.io.rx := io.rx
  io.tx <> proto.io.tx
  accel.io <> proto.io.accel
  io.weightWr.foreach(wr => accel.weightWr.get := wr)
  io.coreCycles := accel.debug.cycles
}

/** Reusable reference model and ChiselTest drivers for SNN specs (#15, #16, #17). */
object SnnTestUtils {

  /** 16-bit right-shifting Fibonacci LFSR step (taps 16, 14, 13, 11) per docs/spec.md. */
  def lfsrStep(s: Int): Int = {
    val fb = (s ^ (s >>> 2) ^ (s >>> 3) ^ (s >>> 5)) & 1
    ((s >>> 1) | (fb << 15)) & 0xffff
  }

  /** Little-endian 32-bit unsigned integer decoder. */
  def le32(bs: Seq[Int]): Long =
    bs.zipWithIndex.map { case (b, i) => b.toLong << (8 * i) }.sum

  /** Bit-exact Scala reference model following docs/spec.md, with signed memWidth overflow checks. */
  def refForward(
      cfg: NetConfig,
      pixels: Seq[Int],
      weights: Seq[Seq[Seq[Int]]],
      thresholds: Seq[Int]
  ): RefResult = {
    var lfsr = cfg.lfsrSeed & 0xffff
    val mem = Array.tabulate(cfg.numLayers)(l => Array.fill(cfg.fanOut(l))(0))
    val outCounts = Array.fill(cfg.layers.last)(0)
    var activity = 0L
    val traces = ArrayBuffer[TraceEntry]()
    val inputSpikesByStep = ArrayBuffer[Seq[Int]]()

    for (t <- 0 until cfg.timesteps) {
      val inSpikes = ArrayBuffer[Int]()
      for (p <- 0 until cfg.nIn) {
        if (pixels(p) > (lfsr & 0xff)) inSpikes += p
        lfsr = lfsrStep(lfsr)
      }
      inputSpikesByStep += inSpikes.toSeq

      var curSpikes: Seq[Int] = inSpikes.toSeq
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
            if (l == cfg.numLayers - 1) outCounts(o) += 1
          }
        }
        curSpikes = nextSpikes.toSeq
      }
    }

    var bestClass = 0
    var bestCount = outCounts(0)
    for (c <- 1 until outCounts.length) {
      if (outCounts(c) > bestCount) {
        bestCount = outCounts(c)
        bestClass = c
      }
    }
    RefResult(bestClass, outCounts.toSeq, activity, traces.toSeq, inputSpikesByStep.toSeq)
  }

  def loadWeights(c: SnnCore, cfg: NetConfig, weights: Seq[Seq[Seq[Int]]]): Unit = {
    val wr = c.weightWr.get
    for (l <- 0 until cfg.numLayers) {
      for (o <- 0 until cfg.fanOut(l); i <- 0 until cfg.fanIn(l)) {
        wr.valid.poke(true.B)
        wr.bits.layer.poke(l.U)
        wr.bits.addr.poke((o * cfg.fanIn(l) + i).U)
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
        val cyc = c.debug.cycles.peek().litValue.toLong
        assert(cyc == k + 1L, s"debug.cycles ($cyc) must match wall-clock cycles (${k + 1})")
        c.clock.step()
        c.io.done.expect(false.B)
        c.io.busy.expect(false.B)
        c.debug.trace.valid.expect(false.B)
        return HwResult(pred, counts, act, cyc, traces.toSeq)
      }
      c.clock.step()
      k += 1
    }
    throw new AssertionError(s"SnnCore did not assert done within $maxCycles cycles")
  }
}
