package snn

import chisel3._
import chisel3.util._
import common._

/** Trace bundle emitted once per neuron update so testbenches (#17) can verify
  * bit-exact membrane potentials and spikes against the Python golden model.
  * Unconnected outputs are pruned during FPGA synthesis.
  */
class NeuronTrace(fanOut: Int, memWidth: Int) extends Bundle {
  val neuron = UInt(log2Up(fanOut).W)
  val vPost = SInt(memWidth.W)
  val fired = Bool()
}

/** Banked weight-write bundle for runtime weight loading in unit tests.
  * Matches docs/spec.md: neuron o resides in bank (o % P) at address (o / P) * fanIn + i.
  */
class BankedMemWrite[T <: Data](numBanks: Int, maxBankDepth: Int, gen: T) extends Bundle {
  val bank = UInt(log2Up(numBanks max 2).W)
  val addr = UInt(log2Up(maxBankDepth).W)
  val data = gen
}

/** Time-multiplexed LIF neuron layer with banked BRAM membrane potentials (SyncRam)
  * and banked int8 weights (WeightMem) supporting common.num_pe >= 1 parallelism.
  *
  * With P = numPe (effective banks effPe = numPe min fanOut), neuron o resides in
  * bank (o % effPe) at group g = o / effPe and weight address g * fanIn + i.
  *
  * For a single time step, walks neuron groups g = 0 until ceil(fanOut / effPe):
  *   1. sLeak: Read V[g] from each active bank's membrane BRAM (or 0 on firstStep) and leak in parallel.
  *   2. sIntegrate: Broadcast each active input spike index i to all active weight banks and
  *      accumulate V[p] <- V[p] + W_p[g, i] in parallel (1 spike/cycle pipelined).
  *   3. sFire: Emit spikes and traces in exact ascending neuron order 0 .. fanOut-1 and write V_next
  *      back to membrane BRAM. When effPe == 1 this runs in a single cycle per neuron; when effPe > 1
  *      it drains active lanes 0 .. activeInGroup-1 one per cycle.
  *
  * Only active input spikes trigger weight reads, keeping the datapath natively
  * event-driven for both LFSR rate-coded MNIST (#15) and AER N-MNIST (#16).
  */
class SnnLayer(
    val fanIn: Int,
    val fanOut: Int,
    val weightBits: Int,
    val memWidth: Int,
    val leakShift: Int,
    val threshold: Int,
    val resetSubtract: Boolean,
    val weightInitFile: Option[String] = None,
    val numPe: Int = 1,
    val weightBankInitFiles: Seq[Option[String]] = Seq.empty
) extends Module {
  require(fanIn > 1 && fanOut > 1, "layer dimensions must exceed 1 for SyncReadMem")
  require(numPe >= 1, s"numPe must be >= 1, got $numPe")
  require(leakShift >= 0 && leakShift < memWidth, s"invalid leakShift=$leakShift for memWidth=$memWidth")
  require(
    threshold >= 0 && BigInt(threshold) < (BigInt(1) << (memWidth - 1)),
    s"threshold=$threshold out of range for signed memWidth=$memWidth"
  )

  val effPe = numPe min fanOut
  val numGroups = (fanOut + effPe - 1) / effPe
  val lastGroupActive = if (fanOut % effPe == 0) effPe else (fanOut % effPe)

  val bankNeurons: Seq[Int] = (0 until effPe).map(b => (fanOut - 1 - b) / effPe + 1)
  val bankWeightDepths: Seq[Int] = bankNeurons.map(_ * fanIn)
  val bankWeightAddrWs: Seq[Int] = bankWeightDepths.map(d => log2Up(d))
  val bankMemDepths: Seq[Int] = bankNeurons.map(_ max 2)
  val bankMemAddrWs: Seq[Int] = bankMemDepths.map(d => log2Up(d))

  val maxBankWeightDepth = numGroups * fanIn
  val rowBaseW = log2Up(maxBankWeightDepth)
  val inIdxW = log2Up(fanIn)
  val inCntW = log2Up(fanIn + 1)
  val outIdxW = log2Up(fanOut)
  val grpIdxW = log2Up(numGroups max 2)

  val resolvedBankInitFiles: Seq[Option[String]] =
    if (weightBankInitFiles.nonEmpty) {
      require(
        weightBankInitFiles.length == effPe,
        s"expected $effPe weight bank init files (numPe=$numPe, fanOut=$fanOut), got ${weightBankInitFiles.length}"
      )
      weightBankInitFiles
    } else {
      require(
        weightInitFile.isEmpty || effPe == 1,
        "use weightBankInitFiles when effPe > 1"
      )
      Seq.fill(effPe)(weightInitFile)
    }

  val io = IO(new Bundle {
    val start = Input(Bool())
    val firstStep = Input(Bool())
    val numInSpikes = Input(UInt(inCntW.W))

    // 1-cycle-latency read port into caller's active-spike index buffer
    val inSpikeRdAddr = Output(UInt(inIdxW.W))
    val inSpikeRdEn = Output(Bool())
    val inSpikeRdData = Input(UInt(inIdxW.W))

    // Optional weight write port for unit tests (tie wr.valid low for synthesis)
    val weightWr = Flipped(Valid(new BankedMemWrite(effPe, maxBankWeightDepth, SInt(weightBits.W))))

    val busy = Output(Bool())
    val done = Output(Bool())
    val outSpike = Valid(UInt(outIdxW.W))
    val synEvents = Output(UInt(32.W))
    val memTrace = Valid(new NeuronTrace(fanOut, memWidth))
  })

  val weightBanks = (0 until effPe).map { p =>
    Module(new WeightMem(bankWeightDepths(p), weightBits, resolvedBankInitFiles(p)))
  }
  val memRams = (0 until effPe).map { p =>
    Module(new SyncRam(bankMemDepths(p), SInt(memWidth.W)))
  }

  val sIdle :: sLeak :: sIntegrate :: sFire :: Nil = Enum(4)
  val state = RegInit(sIdle)

  val g = RegInit(0.U(grpIdxW.W))
  val rowBase = RegInit(0.U(rowBaseW.W))
  val neuronBase = if (effPe > 1) Some(RegInit(0.U(outIdxW.W))) else None
  val lane = if (effPe > 1) Some(RegInit(0.U(log2Up(effPe).W))) else None
  val k = RegInit(0.U(inCntW.W))
  val nSpikesReg = RegInit(0.U(inCntW.W))
  val firstStepReg = RegInit(false.B)
  val vAcc = RegInit(VecInit(Seq.fill(effPe)(0.S(memWidth.W))))
  val s1Valid = RegInit(false.B)
  val s2Valid = RegInit(false.B)
  val synEventsReg = RegInit(0.U(32.W))

  val isLastGroup = g === (numGroups - 1).U
  val activeInGroup = Mux(isLastGroup, lastGroupActive.U(log2Up(effPe + 1).W), effPe.U(log2Up(effPe + 1).W))
  def laneActiveAt(p: Int, lastGrp: Bool): Bool =
    if (p < lastGroupActive) true.B else !lastGrp

  // Defaults
  for (p <- 0 until effPe) {
    weightBanks(p).io.wr.valid := io.weightWr.valid && (io.weightWr.bits.bank === p.U)
    weightBanks(p).io.wr.bits.addr := io.weightWr.bits.addr(bankWeightAddrWs(p) - 1, 0)
    weightBanks(p).io.wr.bits.data := io.weightWr.bits.data
    weightBanks(p).io.rdAddr := 0.U
    weightBanks(p).io.rdEn := false.B

    memRams(p).io.rdAddr := 0.U
    memRams(p).io.rdEn := false.B
    memRams(p).io.wr.valid := false.B
    memRams(p).io.wr.bits.addr := g(bankMemAddrWs(p) - 1, 0)
    memRams(p).io.wr.bits.data := 0.S
  }

  io.inSpikeRdAddr := 0.U
  io.inSpikeRdEn := false.B

  io.busy := state =/= sIdle
  io.done := false.B
  io.outSpike.valid := false.B
  io.outSpike.bits := 0.U
  io.synEvents := synEventsReg
  io.memTrace.valid := false.B
  io.memTrace.bits.neuron := 0.U
  io.memTrace.bits.vPost := 0.S
  io.memTrace.bits.fired := false.B

  switch(state) {
    is(sIdle) {
      when(io.start) {
        g := 0.U
        rowBase := 0.U
        neuronBase.foreach(_ := 0.U)
        lane.foreach(_ := 0.U)
        k := 0.U
        nSpikesReg := io.numInSpikes
        firstStepReg := io.firstStep
        synEventsReg := 0.U
        s1Valid := false.B
        s2Valid := false.B
        for (p <- 0 until effPe) {
          memRams(p).io.rdAddr := 0.U
          memRams(p).io.rdEn := !io.firstStep
        }
        state := sLeak
      }
    }

    is(sLeak) {
      for (p <- 0 until effPe) {
        val vOld = Mux(firstStepReg, 0.S(memWidth.W), memRams(p).io.rdData)
        when(laneActiveAt(p, isLastGroup)) {
          vAcc(p) := LifUnit.leak(vOld, leakShift)
        }
      }
      when(nSpikesReg === 0.U) {
        lane.foreach(_ := 0.U)
        state := sFire
      }.otherwise {
        io.inSpikeRdAddr := 0.U
        io.inSpikeRdEn := true.B
        k := 1.U
        s1Valid := true.B
        s2Valid := false.B
        state := sIntegrate
      }
    }

    is(sIntegrate) {
      // Stage 0: request next active input spike index from spike buffer
      val reqNext = k < nSpikesReg
      when(reqNext) {
        io.inSpikeRdAddr := k(inIdxW - 1, 0)
        io.inSpikeRdEn := true.B
        k := k + 1.U
      }
      s1Valid := reqNext

      // Stage 1: broadcast returned spike index i to all active weight banks
      val wAddr = rowBase + io.inSpikeRdData
      when(s1Valid) {
        for (p <- 0 until effPe) {
          weightBanks(p).io.rdAddr := wAddr(bankWeightAddrWs(p) - 1, 0)
          weightBanks(p).io.rdEn := laneActiveAt(p, isLastGroup)
        }
      }
      s2Valid := s1Valid

      // Stage 2: accumulate returned weights in parallel across active banks
      when(s2Valid) {
        for (p <- 0 until effPe) {
          when(laneActiveAt(p, isLastGroup)) {
            vAcc(p) := vAcc(p) + weightBanks(p).io.rdData
          }
        }
        synEventsReg := synEventsReg + activeInGroup
      }

      when(!reqNext && !s1Valid && s2Valid) {
        lane.foreach(_ := 0.U)
        state := sFire
      }
    }

    is(sFire) {
      if (effPe == 1) {
        val (fired, vNext) = LifUnit.fireReset(vAcc(0), threshold.S(memWidth.W), resetSubtract)
        memRams(0).io.wr.valid := true.B
        memRams(0).io.wr.bits.addr := g(bankMemAddrWs(0) - 1, 0)
        memRams(0).io.wr.bits.data := vNext

        io.outSpike.valid := fired
        io.outSpike.bits := g(outIdxW - 1, 0)

        io.memTrace.valid := true.B
        io.memTrace.bits.neuron := g(outIdxW - 1, 0)
        io.memTrace.bits.vPost := vNext
        io.memTrace.bits.fired := fired

        when(isLastGroup) {
          io.done := true.B
          state := sIdle
        }.otherwise {
          val nextG = g + 1.U
          g := nextG
          rowBase := rowBase + fanIn.U
          memRams(0).io.rdAddr := nextG(bankMemAddrWs(0) - 1, 0)
          memRams(0).io.rdEn := !firstStepReg
          state := sLeak
        }
      } else {
        val curLane = lane.get
        val curNeuron = neuronBase.get + curLane
        val (fired, vNext) = LifUnit.fireReset(vAcc(curLane), threshold.S(memWidth.W), resetSubtract)

        for (p <- 0 until effPe) {
          when(curLane === p.U) {
            memRams(p).io.wr.valid := true.B
            memRams(p).io.wr.bits.addr := g(bankMemAddrWs(p) - 1, 0)
            memRams(p).io.wr.bits.data := vNext
          }
        }

        io.outSpike.valid := fired
        io.outSpike.bits := curNeuron

        io.memTrace.valid := true.B
        io.memTrace.bits.neuron := curNeuron
        io.memTrace.bits.vPost := vNext
        io.memTrace.bits.fired := fired

        val lastLane = curLane === (activeInGroup - 1.U)
        when(lastLane) {
          when(isLastGroup) {
            io.done := true.B
            state := sIdle
          }.otherwise {
            val nextG = g + 1.U
            val nextIsLast = nextG === (numGroups - 1).U
            g := nextG
            rowBase := rowBase + fanIn.U
            neuronBase.get := neuronBase.get + effPe.U
            for (p <- 0 until effPe) {
              memRams(p).io.rdAddr := nextG(bankMemAddrWs(p) - 1, 0)
              memRams(p).io.rdEn := !firstStepReg && laneActiveAt(p, nextIsLast)
            }
            state := sLeak
          }
        }.otherwise {
          curLane := curLane + 1.U
        }
      }
    }
  }
}
