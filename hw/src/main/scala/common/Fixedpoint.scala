package common

import chisel3._
import chisel3.util._

object FixedPoint {

  /** ANN accumulator: int8 x uint8 products summed over nIn inputs. */
  def accWidth(wW: Int, wA: Int, nIn: Int): Int = wW + wA + log2Ceil(nIn)

  /** SNN membrane: sum of int8 weights over nIn inputs, +1 bit of headroom. */
  def memWidth(wW: Int, nIn: Int): Int = wW + log2Ceil(nIn) + 1

  /** Clamp a signed value to [0, 2^bits - 1]. ReLU + saturation. */
  def clampUnsigned(x: SInt, bits: Int): UInt = {
    val max = (BigInt(1) << bits) - 1
    val xp = x.pad(bits + 1)
    Mux(xp < 0.S, 0.U(bits.W), Mux(xp > max.S, max.U(bits.W), xp(bits - 1, 0)))
  }

  /** a = clamp((acc * m) >> s, 0, 2^outBits - 1), with m and s fixed at elaboration.
    * >> is arithmetic (floor), matching Python's >> on ints in the golden model.
    */
  def requant(acc: SInt, m: Int, s: Int, outBits: Int): UInt = {
    require(m >= 0 && s >= 0)
    val prod = acc * m.S
    clampUnsigned(prod >> s, outBits)
  }
}