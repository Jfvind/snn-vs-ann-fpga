import chisel3._
import chisel3.util._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import common._

class UartLoopback extends Module {
  val io = IO(new Bundle {
    val in = Flipped(Decoupled(UInt(8.W)))
    val out = Valid(UInt(8.W))
  })
  val tx = Module(new UartTx(1000000, 100000)) // 10 cycles per bit
  val rx = Module(new UartRx(1000000, 100000))
  tx.io.in <> io.in
  rx.io.rxd := tx.io.txd
  io.out := rx.io.out
}

/** Protocol + dummy accelerator, with no UART, so bytes go in and out directly. */
class ProtoHarness(nIn: Int) extends Module {
  val io = IO(new Bundle {
    val rx = Flipped(Valid(UInt(8.W)))
    val tx = Decoupled(UInt(8.W))
  })
  val proto = Module(new HostProtocol(nIn))
  val accel = Module(new DummyAccel(nIn))
  proto.io.rx := io.rx
  io.tx <> proto.io.tx
  accel.io <> proto.io.accel
}

class TopSpec extends AnyFlatSpec with ChiselScalatestTester {

  "UART" should "loop bytes back through TX and RX" in {
    test(new UartLoopback) { c =>
      c.clock.setTimeout(0)
      for (byte <- Seq(0x00, 0xa5, 0xff, 0x3c)) {
        c.io.in.valid.poke(true.B)
        c.io.in.bits.poke(byte.U)
        c.clock.step()
        c.io.in.valid.poke(false.B)

        var got: Option[BigInt] = None
        var n = 0
        while (got.isEmpty && n < 200) {
          if (c.io.out.valid.peek().litToBoolean) got = Some(c.io.out.bits.peek().litValue)
          c.clock.step()
          n += 1
        }
        assert(got.contains(BigInt(byte)), f"sent 0x$byte%02x, got $got")
        c.clock.step(20) // let the stop bit finish
      }
    }
  }

  def send(c: ProtoHarness, bytes: Seq[Int]): Unit = {
    for (b <- bytes) {
      c.io.rx.valid.poke(true.B)
      c.io.rx.bits.poke(b.U)
      c.clock.step()
    }
    c.io.rx.valid.poke(false.B)
  }

  def receive(c: ProtoHarness, n: Int, maxCycles: Int = 1000): Seq[Int] = {
    var out = Seq.empty[Int]
    var k = 0
    c.io.tx.ready.poke(true.B)
    while (out.length < n && k < maxCycles) {
      if (c.io.tx.valid.peek().litToBoolean) out :+= c.io.tx.bits.peek().litValue.toInt
      c.clock.step()
      k += 1
    }
    out
  }

  def le32(bytes: Seq[Int]): Long = bytes.zipWithIndex.map { case (b, i) => b.toLong << (8 * i) }.sum

  "HostProtocol" should "answer ping" in {
    test(new ProtoHarness(16)) { c =>
      send(c, Seq(0x7f))
      assert(receive(c, 1) == Seq(0x7f))
    }
  }

  it should "classify an image with the dummy accelerator" in {
    val nIn = 16
    test(new ProtoHarness(nIn)) { c =>
      val pixels = (1 to nIn) // sum = 136, so class 6
      send(c, 0x01 +: pixels)
      val r = receive(c, 10)
      assert(r.length == 10, s"got ${r.length} bytes")
      assert(r(0) == 0x00, "status")
      assert(r(1) == pixels.sum % 10, "class")
      assert(le32(r.slice(2, 6)) >= nIn, "cycles")
      assert(le32(r.slice(6, 10)) == nIn, "activity")
    }
  }

  it should "accept an event stream" in {
    test(new ProtoHarness(16)) { c =>
      val events = Seq(0x0401, 0x0802) // (t=1, addr=1), (t=2, addr=2)
      val payload = Seq(events.length & 0xff, events.length >> 8) ++
        events.flatMap(e => Seq(e & 0xff, e >> 8))
      send(c, 0x02 +: payload)
      val r = receive(c, 10)
      assert(r.length == 10 && r(0) == 0x00)
    }
  }

  it should "report an error for an unknown command" in {
    test(new ProtoHarness(16)) { c =>
      send(c, Seq(0x55))
      val r = receive(c, 10)
      assert(r.head == 0xee)
    }
  }
}