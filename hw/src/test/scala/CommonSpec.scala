import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import common._

class RequantHarness(m: Int, s: Int) extends Module {
  val io = IO(new Bundle {
    val acc = Input(SInt(26.W))
    val out = Output(UInt(8.W))
  })
  io.out := FixedPoint.requant(io.acc, m, s, 8)
}

class CommonSpec extends AnyFlatSpec with ChiselScalatestTester {

  "FixedPoint widths" should "match docs/spec.md" in {
    assert(FixedPoint.accWidth(8, 8, 784) == 26)
    assert(FixedPoint.accWidth(8, 8, 128) == 23)
    assert(FixedPoint.memWidth(8, 784) == 19)
    assert(FixedPoint.memWidth(8, 128) == 16)
  }

  "requant" should "scale, floor and clamp to uint8" in {
    test(new RequantHarness(m = 3, s = 4)) { c =>
      val cases = Seq(1000 -> 187, 0 -> 0, -50 -> 0, 100000 -> 255, 5 -> 0, 6 -> 1)
      for ((acc, exp) <- cases) {
        c.io.acc.poke(acc.S)
        c.io.out.expect(exp.U, s"acc=$acc")
      }
    }
  }

  "WeightMem" should "store and read back signed values" in {
    test(new WeightMem(16, 8)) { c =>
      val values = Seq(-128, -3, 0, 1, 127)
      for ((v, a) <- values.zipWithIndex) {
        c.io.wr.valid.poke(true.B)
        c.io.wr.bits.addr.poke(a.U)
        c.io.wr.bits.data.poke(v.S)
        c.clock.step()
      }
      c.io.wr.valid.poke(false.B)
      for ((v, a) <- values.zipWithIndex) {
        c.io.rdAddr.poke(a.U)
        c.io.rdEn.poke(true.B)
        c.clock.step()
        c.io.rdData.expect(v.S)
      }
    }
  }

  "LayerSequencer" should "visit every (out, in) pair once and pulse done once" in {
    val nOut = 3
    val nIn = 4
    test(new LayerSequencer(nOut, nIn)) { c =>
      c.io.start.poke(true.B)
      c.clock.step()
      c.io.start.poke(false.B)

      var steps = Seq.empty[(BigInt, BigInt)]
      var dones = 0
      for (_ <- 0 until nOut * nIn + 5) {
        if (c.io.step.valid.peek().litToBoolean) {
          val o = c.io.step.bits.out.peek().litValue
          val i = c.io.step.bits.in.peek().litValue
          c.io.step.bits.first.expect((i == 0).B)
          c.io.step.bits.last.expect((i == nIn - 1).B)
          steps :+= (o -> i)
        }
        if (c.io.done.peek().litToBoolean) dones += 1
        c.clock.step()
      }
      val expected = for (o <- 0 until nOut; i <- 0 until nIn) yield (BigInt(o), BigInt(i))
      assert(steps == expected)
      assert(dones == 1)
      c.io.busy.expect(false.B)
    }
  }
}