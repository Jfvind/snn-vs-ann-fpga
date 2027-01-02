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
  val inSpikes = Output(UInt(32.W))
  val layerSpikes = Output(Vec(cfg.numLayers, UInt(32.W)))
  val trace = Valid(new CoreTrace(cfg))
}

/** Runtime weight-write bundle used in unit tests when .hex files are not provided. */
class CoreWeightWrite(cfg: NetConfig) extends Bundle {
  private val maxBankDepth = (0 until cfg.numLayers).map { l =>
    val effPe = cfg.effPe(l)
    val numGroups = (cfg.fanOut(l) + effPe - 1) / effPe
    numGroups * cfg.fanIn(l)
  }.max
  val layer = UInt(log2Up(cfg.numLayers max 2).W)
  val bank = UInt(log2Up(cfg.numPe max 2).W)
  val addr = UInt(log2Up(maxBankDepth).W)
  val data = SInt(cfg.weightBits.W)
}

/** Multi-layer time-multiplexed SNN accelerator implementing Accelerator(cfg.nIn).
  *
  * Supports two input modes selected by io.useEvents on io.start:
  *   - Image mode (useEvents = false, 0x01): rate-encodes stored uint8 pixels via the 16-bit LFSR
  *     at each time step t = 0 until cfg.timesteps.
  *   - AER event mode (useEvents = true, 0x02): bypasses the LFSR and feeds time-sorted 16-bit
  *     address-events ([15:10] timestep, [9:0] input address) buffered in eventRam directly into
  *     layer 0 so only incoming spikes trigger weight reads.
  *
  * For each inference:
  *   - Resets output spike counters, activity, spike telemetry counters, and cycle counter.
  *   - Runs each SnnLayer sequentially per timestep, forwarding firing indices to the next layer.
  *   - Increments per-class output spike counters on final-layer spikes.
  *   - Selects the class with the highest spike count (ties go to the lowest index).
  */
class SnnCore(
    val cfg: NetConfig,
    weightInitFiles: Seq[Seq[Option[String]]] = Seq.empty,
    thresholds: Seq[Int] = Seq.empty,
    enableWeightWrite: Boolean = false,
    val maxEvents: Int = 8192
) extends Accelerator(cfg.nIn) {
  require(cfg.layers.last <= 16, "output classes must fit in 4-bit AccelIO.result")
  require(cfg.numPe >= 1, s"num_pe must be >= 1, got ${cfg.numPe}")
  require(cfg.activationBits == 8, "SnnCore requires 8-bit pixels/activations")
  require(cfg.nIn <= 1024, "AER 10-bit input address field supports at most 1024 inputs")
  require(maxEvents > 1, "maxEvents must exceed 1 for SyncReadMem")
  require(
    weightInitFiles.isEmpty || weightInitFiles.length == cfg.numLayers,
    s"expected 0 or ${cfg.numLayers} weightInitFiles layer entries, got ${weightInitFiles.length}"
  )

  val nOut = cfg.layers.last
  val cntW = log2Ceil(cfg.timesteps + 1)
  val maxMemW = (0 until cfg.numLayers).map(cfg.memWidth).max
  val evAddrW = log2Up(maxEvents)
  val evCntW = log2Up(maxEvents + 1)

  val debug = IO(new SnnDebugIO(cfg))
  val weightWr = if (enableWeightWrite) Some(IO(Flipped(Valid(new CoreWeightWrite(cfg))))) else None

  // Input image buffer (0x01), rate-encoding LFSR, and AER event buffer (0x02)
  val pixelRam = Module(new SyncRam(cfg.nIn, UInt(cfg.activationBits.W)))
  val lfsr = Module(new Lfsr16(cfg.lfsrSeed))
  val eventRam = Module(new SyncRam(maxEvents, UInt(16.W)))

  // Per-layer active-spike index buffers and time-multiplexed LIF engines
  val spikeBufs = (0 until cfg.numLayers).map { l =>
    Module(new SyncRam(cfg.fanIn(l), UInt(log2Up(cfg.fanIn(l)).W)))
  }

  val layers = (0 until cfg.numLayers).map { l =>
    val thr = thresholds.lift(l).getOrElse(cfg.snnThreshold(l))
    val bankFiles = weightInitFiles.lift(l).getOrElse(Seq.empty)
    Module(
      new SnnLayer(
        fanIn = cfg.fanIn(l),
        fanOut = cfg.fanOut(l),
        weightBits = cfg.weightBits,
        memWidth = cfg.memWidth(l),
        leakShift = cfg.leakShift,
        threshold = thr,
        resetSubtract = cfg.resetSubtract,
        weightInitFile = None,
        numPe = cfg.numPe,
        weightBankInitFiles = bankFiles
      )
    )
  }

  val sIdle :: sEncode :: sLoadEvents :: sLaunchLayer :: sRunLayer :: sArgmax :: Nil = Enum(6)
  val state = RegInit(sIdle)

  val t = RegInit(0.U(log2Up(cfg.timesteps max 2).W))
  val curLayer = RegInit(0.U(log2Up(cfg.numLayers max 2).W))
  val pixEval = RegInit(0.U(log2Up(cfg.nIn).W))
  val useEventsReg = RegInit(false.B)
  val evWrCount = RegInit(0.U(evCntW.W))
  val evTotal = RegInit(0.U(evCntW.W))
  val evRdPtr = RegInit(0.U(evCntW.W))
  val spikeCounts = (0 until cfg.numLayers).map { l =>
    RegInit(0.U(log2Up(cfg.fanIn(l) + 1).W))
  }
  val outCounts = RegInit(VecInit(Seq.fill(nOut)(0.U(cntW.W))))
  val totalActivity = RegInit(0.U(32.W))
  val inSpikesTotal = RegInit(0.U(32.W))
  val layerSpikesTotal = RegInit(VecInit(Seq.fill(cfg.numLayers)(0.U(32.W))))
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

  // AER event ingestion while idle (HostProtocol drains evQ before pulsing start).
  // Keep ready high while idle even if full so oversized streams drain without deadlock;
  // drop events with out-of-range timestep or input address before storing.
  val evInTs = io.event.bits(15, 10)
  val evInAddr = io.event.bits(9, 0)
  val evInValid = (evInTs < cfg.timesteps.U) && (evInAddr < cfg.nIn.U)
  val canAcceptEvent = (state === sIdle) && !io.start
  val storeEvent = canAcceptEvent && io.event.valid && evInValid && (evWrCount < maxEvents.U)

  io.event.ready := canAcceptEvent
  eventRam.io.wr.valid := storeEvent
  eventRam.io.wr.bits.addr := evWrCount(evAddrW - 1, 0)
  eventRam.io.wr.bits.data := io.event.bits
  eventRam.io.rdAddr := 0.U
  eventRam.io.rdEn := false.B
  when(storeEvent) {
    evWrCount := evWrCount + 1.U
  }

  // Connect each layer's spike-buffer read port, test weight-write port, and default controls.
  for ((layer, l) <- layers.zipWithIndex) {
    val effPe = cfg.effPe(l)
    val bankW = log2Up(effPe max 2)
    val maxBankDepth = ((cfg.fanOut(l) + effPe - 1) / effPe) * cfg.fanIn(l)
    spikeBufs(l).io.rdAddr := layer.io.inSpikeRdAddr
    spikeBufs(l).io.rdEn := layer.io.inSpikeRdEn
    layer.io.inSpikeRdData := spikeBufs(l).io.rdData

    layer.io.start := false.B
    layer.io.firstStep := t === 0.U
    layer.io.numInSpikes := spikeCounts(l)

    weightWr match {
      case Some(wr) =>
        layer.io.weightWr.valid := wr.valid && (wr.bits.layer === l.U) && (wr.bits.bank < effPe.U)
        layer.io.weightWr.bits.bank := wr.bits.bank(bankW - 1, 0)
        layer.io.weightWr.bits.addr := wr.bits.addr(log2Up(maxBankDepth) - 1, 0)
        layer.io.weightWr.bits.data := wr.bits.data
      case None =>
        layer.io.weightWr.valid := false.B
        layer.io.weightWr.bits.bank := 0.U
        layer.io.weightWr.bits.addr := 0.U
        layer.io.weightWr.bits.data := 0.S
    }
  }

  // Layer 0 input spike buffer is written by sEncode (image mode) or sLoadEvents (AER mode).
  spikeBufs(0).io.wr.valid := false.B
  spikeBufs(0).io.wr.bits.addr := spikeCounts(0)(log2Up(cfg.nIn) - 1, 0)
  spikeBufs(0).io.wr.bits.data := 0.U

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

  // Per-layer emitted spike counters for activity/energy-proxy telemetry (pruned in Top.sv).
  for ((layer, l) <- layers.zipWithIndex) {
    when(layer.io.outSpike.valid) {
      layerSpikesTotal(l) := layerSpikesTotal(l) + 1.U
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
  debug.inSpikes := inSpikesTotal
  debug.layerSpikes := layerSpikesTotal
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
        t := 0.U
        curLayer := 0.U
        pixEval := 0.U
        useEventsReg := io.useEvents
        spikeCounts(0) := 0.U
        for (c <- 0 until nOut) {
          outCounts(c) := 0.U
        }
        totalActivity := 0.U
        inSpikesTotal := 0.U
        for (l <- 0 until cfg.numLayers) {
          layerSpikesTotal(l) := 0.U
        }
        cycleCount := 0.U
        evWrCount := 0.U

        when(io.useEvents) {
          evTotal := evWrCount
          evRdPtr := 0.U
          when(evWrCount === 0.U) {
            state := sLaunchLayer
          }.otherwise {
            eventRam.io.rdAddr := 0.U
            eventRam.io.rdEn := true.B
            state := sLoadEvents
          }
        }.otherwise {
          lfsr.io.resetSeed := true.B
          pixelRam.io.rdAddr := 0.U
          pixelRam.io.rdEn := true.B
          state := sEncode
        }
      }
    }

    is(sEncode) {
      val spiked = pixelRam.io.rdData > lfsr.io.value(7, 0)
      lfsr.io.step := true.B
      when(spiked) {
        spikeBufs(0).io.wr.valid := true.B
        spikeBufs(0).io.wr.bits.data := pixEval
        spikeCounts(0) := spikeCounts(0) + 1.U
        inSpikesTotal := inSpikesTotal + 1.U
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

    is(sLoadEvents) {
      // eventRam.io.rdData holds eventRam[evRdPtr] (prefetched on the prior cycle).
      val evWord = eventRam.io.rdData
      val evTs = evWord(15, 10)
      val evAddr = evWord(9, 0)
      val nextPtr = evRdPtr + 1.U

      when(evTs > t) {
        // Remaining events belong to future time steps; keep evRdPtr pointing here.
        curLayer := 0.U
        state := sLaunchLayer
      }.otherwise {
        // Consume events matching current timestep t (defensively skip stale evTs < t).
        when((evTs === t) && (evAddr < cfg.nIn.U) && (spikeCounts(0) < cfg.nIn.U)) {
          spikeBufs(0).io.wr.valid := true.B
          spikeBufs(0).io.wr.bits.data := evAddr(log2Up(cfg.nIn) - 1, 0)
          spikeCounts(0) := spikeCounts(0) + 1.U
          inSpikesTotal := inSpikesTotal + 1.U
        }
        evRdPtr := nextPtr
        when(nextPtr === evTotal) {
          curLayer := 0.U
          state := sLaunchLayer
        }.otherwise {
          eventRam.io.rdAddr := nextPtr(evAddrW - 1, 0)
          eventRam.io.rdEn := true.B
        }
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
              spikeCounts(0) := 0.U
              when(useEventsReg) {
                when(evRdPtr < evTotal) {
                  eventRam.io.rdAddr := evRdPtr(evAddrW - 1, 0)
                  eventRam.io.rdEn := true.B
                  state := sLoadEvents
                }.otherwise {
                  state := sLaunchLayer
                }
              }.otherwise {
                pixEval := 0.U
                pixelRam.io.rdAddr := 0.U
                pixelRam.io.rdEn := true.B
                state := sEncode
              }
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
