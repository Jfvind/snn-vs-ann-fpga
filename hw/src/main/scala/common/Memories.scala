package common

import chisel3._
import chisel3.util._
import chisel3.util.experimental.loadMemoryFromFileInline

class MemWrite[T <: Data](depth: Int, gen: T) extends Bundle {
  val addr = UInt(log2Up(depth).W)
  val data = gen
}

/** Weight memory, BRAM-inferable, one-cycle read latency.
  * Contents come from a hex file (docs/spec.md, "Weight files"), stored as two's complement.
  * The write port is for tests and optional runtime loading; tie wr.valid low otherwise.
  */
class WeightMem(depth: Int, width: Int, initFile: Option[String] = None) extends Module {
  require(depth > 1)
  val io = IO(new Bundle {
    val rdAddr = Input(UInt(log2Up(depth).W))
    val rdEn = Input(Bool())
    val rdData = Output(SInt(width.W))
    val wr = Flipped(Valid(new MemWrite(depth, SInt(width.W))))
  })

  val mem = SyncReadMem(depth, UInt(width.W))
  initFile.foreach(f => loadMemoryFromFileInline(mem, f))

  when(io.wr.valid) { mem.write(io.wr.bits.addr, io.wr.bits.data.asUInt) }
  io.rdData := mem.read(io.rdAddr, io.rdEn).asSInt
}

/** Generic read/write RAM for activations and membrane potentials. One-cycle read latency. */
class SyncRam[T <: Data](depth: Int, gen: T) extends Module {
  require(depth > 1)
  val io = IO(new Bundle {
    val rdAddr = Input(UInt(log2Up(depth).W))
    val rdEn = Input(Bool())
    val rdData = Output(gen)
    val wr = Flipped(Valid(new MemWrite(depth, gen)))
  })

  val mem = SyncReadMem(depth, gen)
  when(io.wr.valid) { mem.write(io.wr.bits.addr, io.wr.bits.data) }
  io.rdData := mem.read(io.rdAddr, io.rdEn)
}