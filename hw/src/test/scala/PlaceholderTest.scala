package placeholder

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

class PlaceholderTest extends AnyFlatSpec with ChiselScalatestTester {
    behavior of "Placeholder"
    
    it should "work" in {
        test(new Placeholder) { dut =>
            dut.io.in.poke(true.B)
            dut.io.out.expect(true.B)
        }
    }
}