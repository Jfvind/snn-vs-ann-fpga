package common

import chisel3._
import chisel3.util._

/** UART command protocol from docs/spec.md.
  *   0x01 + nIn pixel bytes            -> classify image
  *   0x02 + u16 count + count x u16    -> classify events (SNN)
  *   0x7F                              -> ping, answers 0x7F
  * Response: status(1) class(1) cycles(4) activity(4), little-endian.
  */
class HostProtocol(nIn: Int) extends Module {
  val io = IO(new Bundle {
    val rx = Flipped(Valid(UInt(8.W)))
    val tx = Decoupled(UInt(8.W))
    val accel = Flipped(new AccelIO(nIn))
    val lastResult = Output(UInt(4.W))
  })

  val CmdImage = 0x01
  val CmdEvents = 0x02
  val CmdPing = 0x7f
  val StatusOk = 0x00
  val StatusErr = 0xee
  val RespLen = 10

  val sIdle :: sPixels :: sCnt0 :: sCnt1 :: sEv0 :: sEv1 :: sStart :: sRun :: sSend :: Nil = Enum(9)
  val state = RegInit(sIdle)

  val idx = RegInit(0.U(16.W))
  val count = RegInit(0.U(16.W))
  val evLo = RegInit(0.U(8.W))
  val useEvents = RegInit(false.B)
  val cycles = RegInit(0.U(32.W))
  val lastResult = RegInit(0.U(4.W))

  val resp = Reg(Vec(RespLen, UInt(8.W)))
  val respLen = RegInit(0.U(4.W))
  val sendIdx = RegInit(0.U(4.W))

  def le32(x: UInt): Seq[UInt] = (0 until 4).map(b => x(8 * b + 7, 8 * b))

  def respond(bytes: Seq[UInt]): Unit = {
    bytes.zipWithIndex.foreach { case (b, k) => resp(k) := b }
    respLen := bytes.length.U
    sendIdx := 0.U
    state := sSend
  }

  def respondError(): Unit = respond(StatusErr.U(8.W) +: Seq.fill(RespLen - 1)(0.U(8.W)))

  // Events are buffered so a slow accelerator never makes us drop UART bytes.
  val evQ = Module(new Queue(UInt(16.W), 16))
  evQ.io.enq.valid := false.B
  evQ.io.enq.bits := Cat(io.rx.bits, evLo) // low byte arrives first
  io.accel.event <> evQ.io.deq

  io.accel.pixel.valid := false.B
  io.accel.pixel.bits.addr := idx(log2Up(nIn) - 1, 0)
  io.accel.pixel.bits.data := io.rx.bits
  io.accel.start := false.B
  io.accel.useEvents := useEvents

  io.tx.valid := state === sSend
  io.tx.bits := resp(sendIdx)
  io.lastResult := lastResult

  switch(state) {
    is(sIdle) {
      when(io.rx.valid) {
        when(io.rx.bits === CmdImage.U) {
          idx := 0.U
          useEvents := false.B
          state := sPixels
        }.elsewhen(io.rx.bits === CmdEvents.U) {
          useEvents := true.B
          state := sCnt0
        }.elsewhen(io.rx.bits === CmdPing.U) {
          respond(Seq(CmdPing.U(8.W)))
        }.otherwise {
          respondError()
        }
      }
    }

    is(sPixels) {
      when(io.rx.valid) {
        io.accel.pixel.valid := true.B
        idx := idx + 1.U
        when(idx === (nIn - 1).U) { state := sStart }
      }
    }

    is(sCnt0) {
      when(io.rx.valid) {
        count := Cat(0.U(8.W), io.rx.bits)
        state := sCnt1
      }
    }
    is(sCnt1) {
      when(io.rx.valid) {
        val c = Cat(io.rx.bits, count(7, 0))
        count := c
        idx := 0.U
        state := Mux(c === 0.U, sStart, sEv0)
      }
    }
    is(sEv0) {
      when(io.rx.valid) {
        evLo := io.rx.bits
        state := sEv1
      }
    }
    is(sEv1) {
      when(io.rx.valid) {
        evQ.io.enq.valid := true.B
        idx := idx + 1.U
        state := Mux(idx === count - 1.U, sStart, sEv0)
      }
    }

    is(sStart) {
      // Wait until the accelerator has taken all events.
      when(evQ.io.count === 0.U && !io.accel.busy) {
        io.accel.start := true.B
        cycles := 0.U
        state := sRun
      }
    }

    is(sRun) {
      cycles := cycles + 1.U
      when(io.accel.done) {
        lastResult := io.accel.result
        respond(
          Seq(StatusOk.U(8.W), Cat(0.U(4.W), io.accel.result)) ++
            le32(cycles + 1.U) ++ le32(io.accel.activity)
        )
      }
    }

    is(sSend) {
      when(io.tx.fire) {
        sendIdx := sendIdx + 1.U
        when(sendIdx === respLen - 1.U) { state := sIdle }
      }
    }
  }
}