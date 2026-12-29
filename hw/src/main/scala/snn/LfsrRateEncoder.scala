package snn

import chisel3._
import chisel3.util._

/** 16-bit maximal-length Fibonacci LFSR for on-chip MNIST rate encoding (docs/spec.md).
  *
  * Taps at 16, 14, 13, 11 (polynomial x^16 + x^14 + x^13 + x^11 + 1), right-shifting:
  *   fb   = state(0) ^ state(2) ^ state(3) ^ state(5)
  *   next = Cat(fb, state(15, 1))
  *
  * A pixel p spikes when p > value(7, 0). The LFSR advances once per pixel per time step
  * and resets to `seed` at the start of each inference so hardware matches the golden model.
  */
class Lfsr16(seed: Int = 0xACE1) extends Module {
  val maskedSeed = seed & 0xffff
  require(maskedSeed != 0, "LFSR seed must be non-zero")

  val io = IO(new Bundle {
    val resetSeed = Input(Bool())
    val step = Input(Bool())
    val value = Output(UInt(16.W))
  })

  val state = RegInit(maskedSeed.U(16.W))
  val fb = state(0) ^ state(2) ^ state(3) ^ state(5)

  when(io.resetSeed) {
    state := maskedSeed.U(16.W)
  }.elsewhen(io.step) {
    state := Cat(fb, state(15, 1))
  }

  io.value := state
}
