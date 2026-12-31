package common

import chisel3._
import chisel3.util._

class PixelWrite(nIn: Int) extends Bundle {
  val addr = UInt(log2Up(nIn).W)
  val data = UInt(8.W)
}

/** Shared interface for the ANN, the SNN and the dummy accelerator.
  * Load the image (pixel writes) or events, pulse start, and wait for done.
  * Cycle counting is done in HostProtocol, so it is measured the same way for all accelerators.
  */
class AccelIO(nIn: Int) extends Bundle {
  val pixel = Flipped(Valid(new PixelWrite(nIn)))
  val event = Flipped(Decoupled(UInt(16.W))) // [15:10] time step, [9:0] input address
  val start = Input(Bool())
  val useEvents = Input(Bool())
  val busy = Output(Bool())
  val done = Output(Bool()) // one-cycle pulse
  val result = Output(UInt(4.W))
  val activity = Output(UInt(32.W)) // MACs (ANN) or synaptic events (SNN)
}

abstract class Accelerator(val nIn: Int) extends Module {
  val io = IO(new AccelIO(nIn))
}

/** Stand-in for bring-up before the real accelerators exist.
  * result = (sum of pixels) mod 10, takes nIn cycles, ignores events.
  */
class DummyAccel(nIn: Int) extends Accelerator(nIn) {
  val seq = Module(new LayerSequencer(1, nIn))
  seq.io.start := io.start

  val sum = RegInit(0.U(20.W))
  when(io.pixel.valid) {
    sum := Mux(io.pixel.bits.addr === 0.U, 0.U, sum) + io.pixel.bits.data
  }

  io.event.ready := true.B
  io.busy := seq.io.busy
  io.done := seq.io.done
  io.result := (sum % 10.U)(3, 0)
  io.activity := nIn.U
}