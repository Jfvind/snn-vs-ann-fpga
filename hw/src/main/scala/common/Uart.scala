package common

import chisel3._
import chisel3.util._

/** 8N1 UART transmitter. */
class UartTx(clockHz: Int, baud: Int) extends Module {
  val io = IO(new Bundle {
    val in = Flipped(Decoupled(UInt(8.W)))
    val txd = Output(Bool())
  })
  val divisor = (clockHz + baud / 2) / baud
  require(divisor >= 4, "clock too slow for this baud rate")

  val cnt = RegInit(0.U(log2Up(divisor).W))
  val shift = RegInit("h3ff".U(10.W)) // idle line is high
  val bitsLeft = RegInit(0.U(4.W))

  io.in.ready := bitsLeft === 0.U
  io.txd := shift(0)

  when(io.in.fire) {
    shift := Cat(1.U(1.W), io.in.bits, 0.U(1.W)) // stop, data (LSB first), start
    bitsLeft := 10.U
    cnt := (divisor - 1).U
  }.elsewhen(bitsLeft =/= 0.U) {
    when(cnt === 0.U) {
      cnt := (divisor - 1).U
      shift := Cat(1.U(1.W), shift(9, 1))
      bitsLeft := bitsLeft - 1.U
    }.otherwise {
      cnt := cnt - 1.U
    }
  }
}

/** 8N1 UART receiver. Samples mid-bit and drops bytes with a bad stop bit. */
class UartRx(clockHz: Int, baud: Int) extends Module {
  val io = IO(new Bundle {
    val rxd = Input(Bool())
    val out = Valid(UInt(8.W))
  })
  val divisor = (clockHz + baud / 2) / baud
  require(divisor >= 4, "clock too slow for this baud rate")

  val rx = RegNext(RegNext(io.rxd, true.B), true.B) // two-flop synchronizer
  val cnt = RegInit(0.U(log2Up(divisor * 3 / 2 + 1).W))
  val bitsLeft = RegInit(0.U(4.W))
  val shift = RegInit(0.U(8.W))
  val valid = RegInit(false.B)

  valid := false.B

  when(bitsLeft === 0.U) {
    when(!rx) { // start bit: wait 1.5 bits to land mid data bit 0
      cnt := (divisor + divisor / 2 - 1).U
      bitsLeft := 9.U // 8 data bits + stop bit
    }
  }.otherwise {
    when(cnt === 0.U) {
      cnt := (divisor - 1).U
      bitsLeft := bitsLeft - 1.U
      when(bitsLeft === 1.U) {
        valid := rx // accept only with a valid stop bit
      }.otherwise {
        shift := Cat(rx, shift(7, 1))
      }
    }.otherwise {
      cnt := cnt - 1.U
    }
  }

  io.out.valid := valid
  io.out.bits := shift
}