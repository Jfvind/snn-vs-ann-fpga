package snn

import chisel3._

/** Leaky Integrate-and-Fire (LIF) arithmetic matching docs/spec.md.
  *
  * Per neuron, per time step:
  *   1. Leak:      V <- V - (V >> leakShift)    (arithmetic shift, matching Python >>)
  *   2. Integrate: V <- V + sum(w_i)            (for each active input spike i)
  *   3. Fire/Reset: if V >= threshold -> spike, V <- V - threshold (subtract) or 0 (zero)
  */
object LifUnit {

  /** Apply exponential decay V - (V >> k) using signed arithmetic right shift. */
  def leak(v: SInt, leakShift: Int): SInt = {
    require(leakShift >= 0, s"leakShift must be non-negative, got $leakShift")
    if (leakShift == 0) {
      if (v.widthKnown) 0.S(v.getWidth.W) else 0.S
    } else {
      v - (v >> leakShift)
    }
  }

  /** Compare membrane potential against threshold and apply configured reset mechanism. */
  def fireReset(v: SInt, threshold: SInt, resetSubtract: Boolean): (Bool, SInt) = {
    val fired = v >= threshold
    val vReset = if (resetSubtract) v - threshold else 0.S
    val vNext = Mux(fired, vReset, v)
    (fired, vNext)
  }
}

/** Standalone combinational LIF step module for unit testing and inspection. */
class LifStep(
    memWidth: Int,
    leakShift: Int,
    threshold: Int,
    resetSubtract: Boolean
) extends Module {
  require(memWidth >= 2)
  require(leakShift >= 0 && leakShift < memWidth, s"invalid leakShift=$leakShift for memWidth=$memWidth")
  require(threshold >= 0 && BigInt(threshold) < (BigInt(1) << (memWidth - 1)))

  val io = IO(new Bundle {
    val vIn = Input(SInt(memWidth.W))
    val synSum = Input(SInt(memWidth.W))
    val vLeaked = Output(SInt(memWidth.W))
    val vPre = Output(SInt(memWidth.W))
    val vOut = Output(SInt(memWidth.W))
    val fired = Output(Bool())
  })

  val vLeak = LifUnit.leak(io.vIn, leakShift)
  val vPre = vLeak + io.synSum
  val (fired, vOut) = LifUnit.fireReset(vPre, threshold.S(memWidth.W), resetSubtract)

  io.vLeaked := vLeak
  io.vPre := vPre
  io.vOut := vOut
  io.fired := fired
}
