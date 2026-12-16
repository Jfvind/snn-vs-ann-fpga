package placeholder

import chisel3._
import chisel3.util._

class Placeholder() extends Module {
    val io = IO(new Bundle{
        val in = Input(Bool())
        val out = Output(Bool())
    })

    io.out := io.in
}

object PlaceholderGen extends App {
    emitVerilog(new Placeholder(), Array("--target-dir", "../hw/vivado/rtl"))
}