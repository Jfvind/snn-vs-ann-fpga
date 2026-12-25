package common

import chisel3._
import chisel3.util._

class SeqStep(nOut: Int, nIn: Int) extends Bundle {
  val out = UInt(log2Up(nOut).W)
  val in = UInt(log2Up(nIn).W)
  val first = Bool() // first input of this output neuron
  val last = Bool()  // last input of this output neuron
}

/** Walks every (out, in) pair of a layer, one step per cycle.
  *   for out in 0 until nOut; for in in 0 until nIn
  * With P processing elements, pass nOut = ceil(fanOut / P) and let `out` select the group.
  *
  * Timing: `done` is high in the same cycle as the last step. Consumers that read
  * memory with the step address should delay `step` and `done` by the memory latency
  * (RegNext for SyncReadMem).
  */
class LayerSequencer(nOut: Int, nIn: Int) extends Module {
  val io = IO(new Bundle {
    val start = Input(Bool())
    val busy = Output(Bool())
    val done = Output(Bool())
    val step = Valid(new SeqStep(nOut, nIn))
  })

  val sIdle :: sRun :: Nil = Enum(2)
  val state = RegInit(sIdle)
  val o = RegInit(0.U(log2Up(nOut).W))
  val i = RegInit(0.U(log2Up(nIn).W))

  val lastI = i === (nIn - 1).U
  val lastO = o === (nOut - 1).U

  io.done := false.B

  switch(state) {
    is(sIdle) {
      when(io.start) {
        o := 0.U
        i := 0.U
        state := sRun
      }
    }
    is(sRun) {
      when(lastI) {
        i := 0.U
        when(lastO) {
          io.done := true.B
          state := sIdle
        }.otherwise {
          o := o + 1.U
        }
      }.otherwise {
        i := i + 1.U
      }
    }
  }

  io.busy := state === sRun
  io.step.valid := state === sRun
  io.step.bits.out := o
  io.step.bits.in := i
  io.step.bits.first := i === 0.U
  io.step.bits.last := lastI
}