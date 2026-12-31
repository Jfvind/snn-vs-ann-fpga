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

/** Time-multiplexed LIF neuron layer with membrane potentials stored in BRAM (SyncRam)
  * and row-major int8 weights stored in WeightMem.
  *
  * For a single time step, walks neurons o = 0 until fanOut:
  *   1. Read V[o] from membrane BRAM (or 0 on firstStep so no clear pass is needed)
  *   2. Leak: V <- V - (V >> leakShift)
  *   3. Integrate: for each active input spike index i in the caller's spike buffer,
  *      read W[o, i] from WeightMem and accumulate V <- V + W[o, i] (1 spike/cycle pipelined)
  *   4. Fire & reset: emit outSpike if V >= threshold, write V_next back to BRAM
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
    val weightInitFile: Option[String] = None
) extends Module {
  require(fanIn > 1 && fanOut > 1, "layer dimensions must exceed 1 for SyncReadMem")
  require(leakShift >= 0 && leakShift < memWidth, s"invalid leakShift=$leakShift for memWidth=$memWidth")
  require(
    threshold >= 0 && BigInt(threshold) < (BigInt(1) << (memWidth - 1)),
    s"threshold=$threshold out of range for signed memWidth=$memWidth"
  )

  val weightDepth = fanOut * fanIn
  val weightAddrW = log2Up(weightDepth)
  val inIdxW = log2Up(fanIn)
  val inCntW = log2Up(fanIn + 1)
  val outIdxW = log2Up(fanOut)

  val io = IO(new Bundle {
    val start = Input(Bool())
    val firstStep = Input(Bool())
    val numInSpikes = Input(UInt(inCntW.W))

    // 1-cycle-latency read port into caller's active-spike index buffer
    val inSpikeRdAddr = Output(UInt(inIdxW.W))
    val inSpikeRdEn = Output(Bool())
    val inSpikeRdData = Input(UInt(inIdxW.W))

    // Optional weight write port for unit tests (tie wr.valid low for synthesis)
    val weightWr = Flipped(Valid(new MemWrite(weightDepth, SInt(weightBits.W))))

    val busy = Output(Bool())
    val done = Output(Bool())
    val outSpike = Valid(UInt(outIdxW.W))
    val synEvents = Output(UInt(32.W))
    val memTrace = Valid(new NeuronTrace(fanOut, memWidth))
  })

  val weights = Module(new WeightMem(weightDepth, weightBits, weightInitFile))
  val memRam = Module(new SyncRam(fanOut, SInt(memWidth.W)))

  val sIdle :: sLeak :: sIntegrate :: sFire :: Nil = Enum(4)
  val state = RegInit(sIdle)

  val o = RegInit(0.U(outIdxW.W))
  val rowBase = RegInit(0.U(weightAddrW.W))
  val k = RegInit(0.U(inCntW.W))
  val nSpikesReg = RegInit(0.U(inCntW.W))
  val firstStepReg = RegInit(false.B)
  val vAcc = RegInit(0.S(memWidth.W))
  val s1Valid = RegInit(false.B)
  val s2Valid = RegInit(false.B)
  val synEventsReg = RegInit(0.U(32.W))

  // Defaults
  weights.io.wr := io.weightWr
  weights.io.rdAddr := 0.U
  weights.io.rdEn := false.B

  memRam.io.rdAddr := 0.U
  memRam.io.rdEn := false.B
  memRam.io.wr.valid := false.B
  memRam.io.wr.bits.addr := o
  memRam.io.wr.bits.data := 0.S

  io.inSpikeRdAddr := 0.U
  io.inSpikeRdEn := false.B

  io.busy := state =/= sIdle
  io.done := false.B
  io.outSpike.valid := false.B
  io.outSpike.bits := o
  io.synEvents := synEventsReg
  io.memTrace.valid := false.B
  io.memTrace.bits.neuron := o
  io.memTrace.bits.vPost := 0.S
  io.memTrace.bits.fired := false.B

  switch(state) {
    is(sIdle) {
      when(io.start) {
        o := 0.U
        rowBase := 0.U
        k := 0.U
        nSpikesReg := io.numInSpikes
        firstStepReg := io.firstStep
        synEventsReg := 0.U
        s1Valid := false.B
        s2Valid := false.B
        memRam.io.rdAddr := 0.U
        memRam.io.rdEn := !io.firstStep
        state := sLeak
      }
    }

    is(sLeak) {
      val vOld = Mux(firstStepReg, 0.S(memWidth.W), memRam.io.rdData)
      vAcc := LifUnit.leak(vOld, leakShift)
      when(nSpikesReg === 0.U) {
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

      // Stage 1: use returned spike index i to fetch W[o, i]
      when(s1Valid) {
        weights.io.rdAddr := rowBase + io.inSpikeRdData
        weights.io.rdEn := true.B
      }
      s2Valid := s1Valid

      // Stage 2: accumulate returned weight into membrane potential
      when(s2Valid) {
        vAcc := vAcc + weights.io.rdData
        synEventsReg := synEventsReg + 1.U
      }

      when(!reqNext && !s1Valid && s2Valid) {
        state := sFire
      }
    }

    is(sFire) {
      val (fired, vNext) = LifUnit.fireReset(vAcc, threshold.S(memWidth.W), resetSubtract)
      memRam.io.wr.valid := true.B
      memRam.io.wr.bits.addr := o
      memRam.io.wr.bits.data := vNext

      io.outSpike.valid := fired
      io.outSpike.bits := o

      io.memTrace.valid := true.B
      io.memTrace.bits.neuron := o
      io.memTrace.bits.vPost := vNext
      io.memTrace.bits.fired := fired

      when(o === (fanOut - 1).U) {
        io.done := true.B
        state := sIdle
      }.otherwise {
        val nextO = o + 1.U
        o := nextO
        rowBase := rowBase + fanIn.U
        memRam.io.rdAddr := nextO
        memRam.io.rdEn := !firstStepReg
        state := sLeak
      }
    }
  }
}
