package common

import scala.io.Source

/** Network parameters from config/network.json (see docs/spec.md).
  * Layer indices are 0-based here: layer 0 is "l1" in the spec and weight files.
  */
case class NetConfig(
    layers: Seq[Int],
    weightBits: Int,
    activationBits: Int,
    numPe: Int,
    timesteps: Int,
    leakShift: Int,
    resetSubtract: Boolean,
    lfsrSeed: Int,
    snnThresholds: Seq[Int] = Seq.empty
) {
  require(layers.length >= 2, "need at least an input and an output layer")
  require(timesteps >= 1 && timesteps <= 64, "timesteps must be in 1..64")
  require(
    snnThresholds.isEmpty || snnThresholds.length == numLayers,
    s"expected 0 or $numLayers SNN thresholds, got ${snnThresholds.length}"
  )

  def nIn: Int = layers.head
  def numLayers: Int = layers.length - 1
  def fanIn(l: Int): Int = layers(l)
  def fanOut(l: Int): Int = layers(l + 1)

  def accWidth(l: Int): Int = FixedPoint.accWidth(weightBits, activationBits, fanIn(l))
  def memWidth(l: Int): Int = FixedPoint.memWidth(weightBits, fanIn(l))

  /** Per-layer SNN firing threshold from export.snn.threshold, with a safe fallback before export runs. */
  def snnThreshold(l: Int, default: Int = 128): Int = snnThresholds.lift(l).getOrElse(default)
}

object NetConfig {
  val defaultPath: String = sys.env.getOrElse("NET_CONFIG", "../config/network.json")

  def load(path: String = defaultPath): NetConfig = {
    val src = Source.fromFile(path)
    val j = try ujson.read(src.mkString) finally src.close()
    val c = j("common")
    val s = j("snn")
    val thresholds = j.obj
      .get("export")
      .flatMap(_.obj.get("snn"))
      .flatMap(_.obj.get("threshold"))
      .map(_.arr.map(_.num.toInt).toSeq)
      .getOrElse(Seq.empty)
    NetConfig(
      layers = c("layers").arr.map(_.num.toInt).toSeq,
      weightBits = c("weight_bits").num.toInt,
      activationBits = c("activation_bits").num.toInt,
      numPe = c("num_pe").num.toInt,
      timesteps = s("timesteps").num.toInt,
      leakShift = s("leak_shift").num.toInt,
      resetSubtract = s("reset").str == "subtract",
      lfsrSeed = s("lfsr_seed").num.toInt,
      snnThresholds = thresholds
    )
  }

  /** Small config for unit tests. No file needed. */
  val tiny: NetConfig = NetConfig(
    layers = Seq(16, 8, 4),
    weightBits = 8,
    activationBits = 8,
    numPe = 1,
    timesteps = 4,
    leakShift = 3,
    resetSubtract = true,
    lfsrSeed = 0xACE1,
    snnThresholds = Seq(64, 64)
  )
}