package snn

import chisel3._
import chisel3.util._
import common._

/** Per-neuron membrane and spike trace across all layers and time steps (for #17). */
class CoreTrace(cfg: NetConfig) extends Bundle {
  private val maxNeurons = cfg.layers.tail.max
  private val maxMemW = (0 until cfg.numLayers).map(cfg.memWidth).max
  val layer = UInt(log2Up(cfg.numLayers max 2).W)
  val timestep = UInt(log2Up(cfg.timesteps max 2).W)
  val neuron = UInt(log2Up(maxNeurons).W)
  val vPost = SInt(maxMemW.W)
  val fired = Bool()
}

/** Diagnostic outputs for standalone benchmarking and golden-model verification.
  * Left unconnected in Top.scala so Vivado prunes them with zero area overhead.
  */
class SnnDebugIO(cfg: NetConfig) extends Bundle {
  private val nOut = cfg.layers.last
  private val cntW = log2Ceil(cfg.timesteps + 1)
  val cycles = Output(UInt(32.W))
  val outCounts = Output(Vec(nOut, UInt(cntW.W)))
  val trace = Valid(new CoreTrace(cfg))
}

/** Runtime weight-write bundle used in unit tests when .hex files are not provided. */
class CoreWeightWrite(cfg: NetConfig) extends Bundle {
  private val maxDepth = (0 until cfg.numLayers).map(l => cfg.fanOut(l) * cfg.fanIn(l)).max
  val layer = UInt(log2Up(cfg.numLayers max 2).W)
  val addr = UInt(log2Up(maxDepth).W)
  val data = SInt(cfg.weightBits.W)
}

/** Multi-layer time-multiplexed SNN accelerator implementing Accelerator(cfg.nIn).
  *
  * For each inference:
  *   - Resets the 16-bit LFSR, output spike counters, activity, and cycle counter.
  *   - For t = 0 until cfg.timesteps:
  *       1. Rate-encodes stored uint8 pixels via LFSR into active input spike indices.
  *       2. Runs each SnnLayer sequentially, forwarding firing indices to the next layer.
  *       3. Increments per-class output spike counters on final-layer spikes.
  *   - Selects the class with the highest spike count (ties go to the lowest index).
  *
  * Issue #16 extends this core with the AER event-driven input path (io.useEvents).
  */
class SnnCore(
    val cfg: NetConfig,
    weightInitFiles: Seq[Option[String]] = Seq.empty,
    thresholds: Seq[Int] = Seq.empty,
    enableWeightWrite: Boolean = false
) extends Accelerator(cfg.nIn) {
  require(cfg.layers.last <= 16, "output classes must fit in 4-bit AccelIO.result")
  require(cfg.numPe == 1, "SnnCore currently supports num_pe = 1")
  require(cfg.activationBits == 8, "SnnCore requires 8-bit pixels/activations")

  val nOut = cfg.layers.last
  val cntW = log2Ceil(cfg.timesteps + 1)
  val maxMemW = (0 until cfg.numLayers).map(cfg.memWidth).max

  val debug = IO(new SnnDebugIO(cfg))
  val weightWr = if (enableWeightWrite) Some(IO(Flipped(Valid(new CoreWeightWrite(cfg))))) else None

  // Input image buffer (written over UART 0x01 before io.start) and rate-encoding LFSR
  val pixelRam = Module(new SyncRam(cfg.nIn, UInt(cfg.activationBits.W)))
  val lfsr = Module(new Lfsr16(cfg.lfsrSeed))

  // Per-layer active-spike index buffers and time-multiplexed LIF engines
  val spikeBufs = (0 until cfg.numLayers).map { l =>
    Module(new SyncRam(cfg.fanIn(l), UInt(log2Up(cfg.fanIn(l)).W)))
  }

  val layers = (0 until cfg.numLayers).map { l =>
    val thr = thresholds.lift(l).getOrElse(cfg.snnThreshold(l))
    val initFile = weightInitFiles.lift(l).flatten
    Module(
      new SnnLayer(
        fanIn = cfg.fanIn(l),
        fanOut = cfg.fanOut(l),
        weightBits = cfg.weightBits,
        memWidth = cfg.memWidth(l),
        leakShift = cfg.leakShift,
        threshold = thr,
        resetSubtract = cfg.resetSubtract,
        weightInitFile = initFile
      )
    )
  }

  val sIdle :: sEncode :: sLaunchLayer :: sRunLayer :: sArgmax :: Nil = Enum(5)
  val state = RegInit(sIdle)

  val t = RegInit(0.U(log2Up(cfg.timesteps max 2).W))
  val curLayer = RegInit(0.U(log2Up(cfg.numLayers max 2).W))
  val pixEval = RegInit(0.U(log2Up(cfg.nIn).W))
  val spikeCounts = (0 until cfg.numLayers).map { l =>
    RegInit(0.U(log2Up(cfg.fanIn(l) + 1).W))
  }
  val outCounts = RegInit(VecInit(Seq.fill(nOut)(0.U(cntW.W))))
  val totalActivity = RegInit(0.U(32.W))
  val cycleCount = RegInit(0.U(32.W))
  val resultReg = RegInit(0.U(4.W))

  // Argmax over output spike counts; strict '>' ensures ties go to the lowest index.
  val (bestIdx, _) = outCounts.zipWithIndex.foldLeft((0.U(4.W), outCounts(0))) {
    case ((bIdx, bCnt), (cnt, idx)) =>
      val better = cnt > bCnt
      (Mux(better, idx.U(4.W), bIdx), Mux(better, cnt, bCnt))
  }

  // Pixel buffer writes occur while idle (HostProtocol loads pixels before pulsing start).
  pixelRam.io.wr.valid := (state === sIdle) && !io.start && io.pixel.valid
  pixelRam.io.wr.bits.addr := io.pixel.bits.addr
  pixelRam.io.wr.bits.data := io.pixel.bits.data
  pixelRam.io.rdAddr := 0.U
  pixelRam.io.rdEn := false.B

  lfsr.io.resetSeed := false.B
  lfsr.io.step := false.B

  // TODO (#16): buffer AER events in event RAM and feed layer 0 when io.useEvents is asserted.
  io.event.ready := true.B

  // Connect each layer's spike-buffer read port, test weight-write port, and default controls.
  for ((layer, l) <- layers.zipWithIndex) {
    val depth = cfg.fanOut(l) * cfg.fanIn(l)
    spikeBufs(l).io.rdAddr := layer.io.inSpikeRdAddr
    spikeBufs(l).io.rdEn := layer.io.inSpikeRdEn
    layer.io.inSpikeRdData := spikeBufs(l).io.rdData

    layer.io.start := false.B
    layer.io.firstStep := t === 0.U
    layer.io.numInSpikes := spikeCounts(l)

    weightWr match {
      case Some(wr) =>
        layer.io.weightWr.valid := wr.valid && (wr.bits.layer === l.U)
        layer.io.weightWr.bits.addr := wr.bits.addr(log2Up(depth) - 1, 0)
        layer.io.weightWr.bits.data := wr.bits.data
      case None =>
        layer.io.weightWr.valid := false.B
        layer.io.weightWr.bits.addr := 0.U
        layer.io.weightWr.bits.data := 0.S
    }
  }

  // Layer 0 input spike buffer is written by sEncode (and AER in #16).
  spikeBufs(0).io.wr.valid := false.B
  spikeBufs(0).io.wr.bits.addr := spikeCounts(0)(log2Up(cfg.nIn) - 1, 0)
  spikeBufs(0).io.wr.bits.data := pixEval

  // Hidden-layer output spikes stream directly into the next layer's spike buffer.
  for (l <- 1 until cfg.numLayers) {
    val prev = layers(l - 1)
    spikeBufs(l).io.wr.valid := prev.io.outSpike.valid
    spikeBufs(l).io.wr.bits.addr := spikeCounts(l)(log2Up(cfg.fanIn(l)) - 1, 0)
    spikeBufs(l).io.wr.bits.data := prev.io.outSpike.bits
    when(prev.io.outSpike.valid) {
      spikeCounts(l) := spikeCounts(l) + 1.U
    }
  }

  // Final-layer spikes accumulate into per-class spike counters.
  when(layers.last.io.outSpike.valid) {
    val idx = layers.last.io.outSpike.bits
    outCounts(idx) := outCounts(idx) + 1.U
  }

  // Latency cycle counter: matches HostProtocol's cycle count to the exact cycle.
  when(state =/= sIdle) {
    cycleCount := cycleCount + 1.U
  }

  // Top-level Accelerator and debug outputs
  io.busy := state =/= sIdle
  io.done := state === sArgmax
  io.result := Mux(state === sArgmax, bestIdx, resultReg)
  io.activity := totalActivity

  debug.cycles := Mux(state === sArgmax, cycleCount + 1.U, cycleCount)
  debug.outCounts := outCounts
  debug.trace.valid := false.B
  debug.trace.bits.layer := 0.U
  debug.trace.bits.timestep := t
  debug.trace.bits.neuron := 0.U
  debug.trace.bits.vPost := 0.S
  debug.trace.bits.fired := false.B
  for ((layer, l) <- layers.zipWithIndex) {
    when(layer.io.memTrace.valid) {
      debug.trace.valid := true.B
      debug.trace.bits.layer := l.U
      debug.trace.bits.neuron := layer.io.memTrace.bits.neuron
      debug.trace.bits.vPost := layer.io.memTrace.bits.vPost.pad(maxMemW)
      debug.trace.bits.fired := layer.io.memTrace.bits.fired
    }
  }

  switch(state) {
    is(sIdle) {
      when(io.start) {
        lfsr.io.resetSeed := true.B
        t := 0.U
        curLayer := 0.U
        pixEval := 0.U
        spikeCounts(0) := 0.U
        for (c <- 0 until nOut) {
          outCounts(c) := 0.U
        }
        totalActivity := 0.U
        cycleCount := 0.U

        pixelRam.io.rdAddr := 0.U
        pixelRam.io.rdEn := true.B
        state := sEncode
      }
    }

    is(sEncode) {
      val spiked = pixelRam.io.rdData > lfsr.io.value(7, 0)
      lfsr.io.step := true.B
      when(spiked) {
        spikeBufs(0).io.wr.valid := true.B
        spikeCounts(0) := spikeCounts(0) + 1.U
      }

      when(pixEval === (cfg.nIn - 1).U) {
        curLayer := 0.U
        state := sLaunchLayer
      }.otherwise {
        val nextPix = pixEval + 1.U
        pixelRam.io.rdAddr := nextPix
        pixelRam.io.rdEn := true.B
        pixEval := nextPix
      }
    }

    is(sLaunchLayer) {
      for ((layer, l) <- layers.zipWithIndex) {
        when(curLayer === l.U) {
          layer.io.start := true.B
          if (l + 1 < cfg.numLayers) {
            spikeCounts(l + 1) := 0.U
          }
        }
      }
      state := sRunLayer
    }

    is(sRunLayer) {
      for ((layer, l) <- layers.zipWithIndex) {
        when(curLayer === l.U && layer.io.done) {
          totalActivity := totalActivity + layer.io.synEvents
          if (l + 1 < cfg.numLayers) {
            curLayer := (l + 1).U
            state := sLaunchLayer
          } else {
            when(t === (cfg.timesteps - 1).U) {
              state := sArgmax
            }.otherwise {
              t := t + 1.U
              curLayer := 0.U
              pixEval := 0.U
              spikeCounts(0) := 0.U
              pixelRam.io.rdAddr := 0.U
              pixelRam.io.rdEn := true.B
              state := sEncode
            }
          }
        }
      }
    }

    is(sArgmax) {
      resultReg := bestIdx
      state := sIdle
    }
  }
}
