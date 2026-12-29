import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.collection.mutable.ArrayBuffer
import scala.util.Random
import common._
import snn._
import top.Top
import SnnTestUtils._

class SnnSpec extends AnyFlatSpec with ChiselScalatestTester {

  /** Build class-discriminative weights for small multi-layer nets so argmax is non-degenerate. */
  private def discriminativeWeights(
      cfg: NetConfig,
      seed: Int,
      boostClass: Int,
      hiddenScale: Int = 25,
      outBoost: Int = 28
  ): Seq[Seq[Seq[Int]]] = {
    val rng = new Random(seed)
    (0 until cfg.numLayers).map { l =>
      val isLast = l == cfg.numLayers - 1
      (0 until cfg.fanOut(l)).map { o =>
        (0 until cfg.fanIn(l)).map { _ =>
          if (!isLast) rng.nextInt(2 * hiddenScale + 1) - (hiddenScale / 2)
          else {
            val base = rng.nextInt(21) - 10
            if (o == boostClass) base + outBoost else base - 4
          }
        }
      }
    }
  }

  private def deleteTempDir(dir: Path): Unit = {
    val stream = Files.list(dir)
    try stream.forEach(Files.deleteIfExists)
    finally stream.close()
    Files.deleteIfExists(dir)
  }

  "LifStep" should "apply arithmetic leak, integrate, fire, and subtract reset across boundaries" in {
    test(new LifStep(memWidth = 16, leakShift = 3, threshold = 100, resetSubtract = true)) { c =>
      val cases = Seq(
        // (vIn, synSum, expLeaked, expPre, expVOut, expFired)
        (0, 50, 0, 50, 50, false),
        (80, 29, 70, 99, 99, false),     // V == threshold - 1 -> must NOT fire
        (80, 30, 70, 100, 0, true),      // V == threshold     -> fires, subtract -> 0
        (80, 45, 70, 115, 15, true),     // V >  threshold     -> fires, subtract -> 15
        (7, 10, 7, 17, 17, false),       // 7 >> 3 == 0 -> leak = 7
        (-1, 0, 0, 0, 0, false),         // -1 >> 3 == -1 (arithmetic) -> -1 - (-1) == 0
        (-7, 0, -6, -6, -6, false),      // -7 >> 3 == -1 -> -7 - (-1) == -6
        (-8, -5, -7, -12, -12, false),   // -8 >> 3 == -1 -> -8 - (-1) == -7
        (-9, 0, -7, -7, -7, false),      // -9 >> 3 == -2 -> -9 - (-2) == -7
        (-15, 0, -13, -13, -13, false),  // -15 >> 3 == -2 -> -15 - (-2) == -13
        (-32768, 0, -28672, -28672, -28672, false), // min signed 16-bit
        (32767, 0, 28672, 28672, 28572, true)       // max signed 16-bit
      )
      for ((vIn, syn, expLeak, expPre, expOut, expFire) <- cases) {
        c.io.vIn.poke(vIn.S)
        c.io.synSum.poke(syn.S)
        c.io.vLeaked.expect(expLeak.S, s"vIn=$vIn")
        c.io.vPre.expect(expPre.S, s"vIn=$vIn syn=$syn")
        c.io.vOut.expect(expOut.S, s"vIn=$vIn syn=$syn")
        c.io.fired.expect(expFire.B, s"vIn=$vIn syn=$syn")
      }
    }
  }

  it should "support reset-to-zero, leakShift = 0, threshold extremes, and reject invalid parameters" in {
    test(new LifStep(memWidth = 16, leakShift = 0, threshold = 50, resetSubtract = false)) { c =>
      // Firing case with positive vIn
      c.io.vIn.poke(40.S)
      c.io.synSum.poke(65.S)
      c.io.vLeaked.expect(0.S)
      c.io.vPre.expect(65.S)
      c.io.fired.expect(true.B)
      c.io.vOut.expect(0.S)

      // Non-firing case with negative vIn and leakShift = 0
      c.io.vIn.poke(-1234.S)
      c.io.synSum.poke(49.S)
      c.io.vLeaked.expect(0.S)
      c.io.vPre.expect(49.S)
      c.io.fired.expect(false.B)
      c.io.vOut.expect(49.S)
    }

    // threshold = 0
    test(new LifStep(memWidth = 16, leakShift = 3, threshold = 0, resetSubtract = true)) { c =>
      c.io.vIn.poke(0.S)
      c.io.synSum.poke(0.S)
      c.io.fired.expect(true.B)
      c.io.vOut.expect(0.S)

      c.io.vIn.poke(0.S)
      c.io.synSum.poke(-1.S)
      c.io.fired.expect(false.B)
      c.io.vOut.expect(-1.S)
    }

    // max positive threshold for signed 16-bit (32767)
    test(new LifStep(memWidth = 16, leakShift = 3, threshold = 32767, resetSubtract = true)) { c =>
      c.io.vIn.poke(0.S)
      c.io.synSum.poke(32767.S)
      c.io.fired.expect(true.B)
      c.io.vOut.expect(0.S)

      c.io.synSum.poke(32766.S)
      c.io.fired.expect(false.B)
      c.io.vOut.expect(32766.S)
    }

    assertThrows[IllegalArgumentException] {
      test(new LifStep(memWidth = 16, leakShift = 16, threshold = 10, resetSubtract = true)) { _ => }
    }
    assertThrows[IllegalArgumentException] {
      test(new LifStep(memWidth = 16, leakShift = 3, threshold = -1, resetSubtract = true)) { _ => }
    }
    assertThrows[IllegalArgumentException] {
      test(new LifStep(memWidth = 16, leakShift = 3, threshold = 32768, resetSubtract = true)) { _ => }
    }
  }

  "Lfsr16" should "match reference sequence, hold when idle, prioritize resetSeed, and have maximal period" in {
    // Independently verify maximal period (2^16 - 1 = 65535) of taps (16, 14, 13, 11).
    var s = 0xACE1
    var period = 0
    do {
      s = lfsrStep(s)
      period += 1
    } while (s != 0xACE1 && period <= 70000)
    assert(period == 65535, s"expected maximal period 65535, got $period")

    // Hardcoded independent reference prefix for right-shifting taps (16, 14, 13, 11) from 0xACE1.
    val knownPrefix = Seq(0xACE1, 0x5670, 0xAB38, 0x559C, 0x2ACE, 0x1567)

    // Seed with high bits set (0x1ACE1) must mask cleanly to 0xACE1.
    test(new Lfsr16(0x1ACE1)) { c =>
      c.io.resetSeed.poke(false.B)
      c.io.step.poke(false.B)

      // Hold check: stepping clock with step = false must keep state unchanged.
      for (_ <- 0 until 3) {
        c.io.value.expect(0xACE1.U)
        c.clock.step()
      }

      var exp = 0xACE1
      for (idx <- 0 until 20) {
        if (idx < knownPrefix.length) {
          assert(exp == knownPrefix(idx))
          c.io.value.expect(knownPrefix(idx).U)
        } else {
          c.io.value.expect(exp.U)
        }
        c.io.step.poke(true.B)
        c.clock.step()
        exp = lfsrStep(exp)
      }

      // Hold check mid-sequence.
      c.io.step.poke(false.B)
      for (_ <- 0 until 3) {
        c.io.value.expect(exp.U)
        c.clock.step()
      }

      // Simultaneous resetSeed and step must reload the seed rather than stepping.
      c.io.resetSeed.poke(true.B)
      c.io.step.poke(true.B)
      c.clock.step()
      c.io.resetSeed.poke(false.B)
      c.io.step.poke(false.B)
      c.io.value.expect(0xACE1.U)
    }

    assertThrows[IllegalArgumentException] { test(new Lfsr16(0)) { _ => } }
    assertThrows[IllegalArgumentException] { test(new Lfsr16(0x10000)) { _ => } }
  }

  "SnnLayer" should "persist membranes, maintain exact pipelined cycle counts, and handle edge spike counts" in {
    val fanIn = 4
    val fanOut = 3
    test(
      new SnnLayerHarness(
        fanIn = fanIn,
        fanOut = fanOut,
        weightBits = 8,
        memWidth = 12,
        leakShift = 3,
        threshold = 50,
        resetSubtract = true
      )
    ) { c =>
      val w = Seq(
        Seq(20, 15, 5, 12),
        Seq(30, 30, -5, 25),
        Seq(-10, -10, -4, 3)
      )
      for (o <- 0 until fanOut; i <- 0 until fanIn) {
        c.io.weightWr.valid.poke(true.B)
        c.io.weightWr.bits.addr.poke((o * fanIn + i).U)
        c.io.weightWr.bits.data.poke(w(o)(i).S)
        c.clock.step()
      }
      c.io.weightWr.valid.poke(false.B)

      def runStep(firstStep: Boolean, spikes: Seq[Int]): (Seq[(Int, Int, Boolean)], Seq[Int], Long, Int) = {
        c.io.busy.expect(false.B)
        c.io.done.expect(false.B)
        for ((idx, pos) <- spikes.zipWithIndex) {
          c.io.spikeWr.valid.poke(true.B)
          c.io.spikeWr.bits.addr.poke(pos.U)
          c.io.spikeWr.bits.data.poke(idx.U)
          c.clock.step()
        }
        c.io.spikeWr.valid.poke(false.B)

        c.io.firstStep.poke(firstStep.B)
        c.io.numInSpikes.poke(spikes.length.U)
        c.io.start.poke(true.B)
        c.clock.step()
        c.io.start.poke(false.B)

        val trace = ArrayBuffer[(Int, Int, Boolean)]()
        val outSpikes = ArrayBuffer[Int]()
        var done = false
        var syn = 0L
        var cycles = 0
        while (!done && cycles < 200) {
          c.io.busy.expect(true.B)
          cycles += 1
          if (c.io.memTrace.valid.peek().litToBoolean) {
            trace += (
              (
                c.io.memTrace.bits.neuron.peek().litValue.toInt,
                c.io.memTrace.bits.vPost.peek().litValue.toInt,
                c.io.memTrace.bits.fired.peek().litToBoolean
              )
            )
          }
          if (c.io.outSpike.valid.peek().litToBoolean) {
            outSpikes += c.io.outSpike.bits.peek().litValue.toInt
          }
          if (c.io.done.peek().litToBoolean) {
            syn = c.io.synEvents.peek().litValue.toLong
            done = true
          }
          c.clock.step()
        }
        assert(done, "SnnLayer did not finish")
        c.io.busy.expect(false.B)
        c.io.done.expect(false.B)
        c.io.outSpike.valid.expect(false.B)
        c.io.memTrace.valid.expect(false.B)
        val expCycles = if (spikes.isEmpty) 2 * fanOut else (spikes.length + 3) * fanOut
        assert(cycles == expCycles, s"expected $expCycles cycles for ${spikes.length} spikes, got $cycles")
        (trace.toSeq, outSpikes.toSeq, syn, cycles)
      }

      // Step 0 (firstStep=true), active spikes [0, 1]:
      val (t0, sp0, syn0, _) = runStep(firstStep = true, spikes = Seq(0, 1))
      assert(t0 == Seq((0, 35, false), (1, 10, true), (2, -20, false)))
      assert(sp0 == Seq(1))
      assert(syn0 == 6)

      // Step 1 (firstStep=false), zero spikes -> leak only, 0 synaptic events, 2*fanOut cycles:
      val (t1, sp1, syn1, _) = runStep(firstStep = false, spikes = Seq.empty)
      assert(t1 == Seq((0, 31, false), (1, 9, false), (2, -17, false)))
      assert(sp1 == Seq.empty)
      assert(syn1 == 0)

      // Step 2 (firstStep=false), single spike at max index fanIn-1 (3):
      val (t2, sp2, syn2, _) = runStep(firstStep = false, spikes = Seq(3))
      assert(t2 == Seq((0, 40, false), (1, 33, false), (2, -11, false)))
      assert(sp2 == Seq.empty)
      assert(syn2 == 3)

      // New inference (firstStep=true) with full-capacity numInSpikes == fanIn (4):
      val (tFull, spFull, synFull, _) = runStep(firstStep = true, spikes = Seq(0, 1, 2, 3))
      assert(tFull == Seq((0, 2, true), (1, 30, true), (2, -21, false)))
      assert(spFull == Seq(0, 1))
      assert(synFull == fanIn * fanOut)
    }

    // Verify leakShift = 0 resets membrane completely each step in SnnLayer
    test(
      new SnnLayerHarness(
        fanIn = 2,
        fanOut = 2,
        weightBits = 8,
        memWidth = 10,
        leakShift = 0,
        threshold = 50,
        resetSubtract = true
      )
    ) { c =>
      val w = Seq(Seq(20, 10), Seq(-15, 5))
      for (o <- 0 until 2; i <- 0 until 2) {
        c.io.weightWr.valid.poke(true.B)
        c.io.weightWr.bits.addr.poke((o * 2 + i).U)
        c.io.weightWr.bits.data.poke(w(o)(i).S)
        c.clock.step()
      }
      c.io.weightWr.valid.poke(false.B)
      c.io.spikeWr.valid.poke(true.B)
      c.io.spikeWr.bits.addr.poke(0.U)
      c.io.spikeWr.bits.data.poke(0.U)
      c.clock.step()
      c.io.spikeWr.valid.poke(false.B)

      for (first <- Seq(true, false)) {
        c.io.firstStep.poke(first.B)
        c.io.numInSpikes.poke(1.U)
        c.io.start.poke(true.B)
        c.clock.step()
        c.io.start.poke(false.B)
        val traces = ArrayBuffer[(Int, Int)]()
        var done = false
        for (_ <- 0 until 30 if !done) {
          if (c.io.memTrace.valid.peek().litToBoolean) {
            traces += ((c.io.memTrace.bits.neuron.peek().litValue.toInt, c.io.memTrace.bits.vPost.peek().litValue.toInt))
          }
          if (c.io.done.peek().litToBoolean) done = true
          c.clock.step()
        }
        assert(done)
        // With leakShift = 0, step 1 must NOT carry over step 0's membrane.
        assert(traces.toSeq == Seq((0, 20), (1, -15)))
      }
    }
  }

  "SnnCore" should "match the reference model bit-for-bit with subtract reset across distinct back-to-back classes" in {
    val cfg = NetConfig.tiny.copy(timesteps = 6)
    val thresholds = Seq(45, 50)
    // Design weights so image 1 activates class 2 and image 2 activates class 3.
    val w0 = (0 until cfg.fanOut(0)).map { o =>
      (0 until cfg.fanIn(0)).map { i =>
        if (o < 4 && i < 8) 18 else if (o >= 4 && i >= 8) 18 else -4
      }
    }
    val w1 = Seq(
      Seq(2, 2, 2, 2, 2, 2, 2, 2),
      Seq(4, 4, 4, 4, 0, 0, 0, 0),
      Seq(22, 22, 22, 22, -6, -6, -6, -6), // strong for first half of pixels -> class 2
      Seq(-6, -6, -6, -6, 22, 22, 22, 22)  // strong for second half of pixels -> class 3
    )
    val weights = Seq(w0, w1)
    val pixels1 = Seq.fill(8)(220) ++ Seq.fill(8)(20)
    val pixels2 = Seq.fill(8)(20) ++ Seq.fill(8)(220)

    val exp1 = refForward(cfg, pixels1, weights, thresholds)
    val exp2 = refForward(cfg, pixels2, weights, thresholds)
    assert(exp1.predClass == 2 && exp2.predClass == 3, s"expected distinct high classes, got ${exp1.predClass}, ${exp2.predClass}")
    assert(exp1.outCounts.distinct.length > 1 && exp2.outCounts.distinct.length > 1)

    test(new SnnCore(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg, weights)

      for ((pixels, exp) <- Seq((pixels1, exp1), (pixels2, exp2))) {
        loadPixels(c, pixels)
        val hw = runInference(c)
        assert(hw.traces == exp.traces, "per-neuron membrane/spike trace mismatch")
        assert(hw.outCounts == exp.outCounts, "output spike counts mismatch")
        assert(hw.predClass == exp.predClass, "predicted class mismatch")
        assert(hw.activity == exp.activity, "synaptic activity count mismatch")
        assert(hw.inSpikes == exp.inSpikes, "input spike counter mismatch")
        assert(hw.layerSpikes == exp.layerSpikes, "per-layer spike counter mismatch")
        assert(hw.cycles > 0)
      }
    }
  }

  it should "match the reference model bit-for-bit with reset-to-zero (distinct from subtract reset)" in {
    val cfg = NetConfig.tiny.copy(resetSubtract = false, leakShift = 2, timesteps = 5)
    val thresholds = Seq(30, 35)
    val weights = discriminativeWeights(cfg, seed = 7, boostClass = 3)
    val rng = new Random(17)
    val pixels = Seq.fill(cfg.nIn)(rng.nextInt(256))

    val exp = refForward(cfg, pixels, weights, thresholds)
    val expSub = refForward(cfg.copy(resetSubtract = true), pixels, weights, thresholds)
    assert(exp.predClass == 3, s"expected class 3 to win, got ${exp.predClass} (${exp.outCounts})")
    assert(exp.outCounts.distinct.length > 1)
    assert(exp.traces != expSub.traces, "test must distinguish reset-to-zero from subtract reset")

    test(new SnnCore(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg, weights)
      loadPixels(c, pixels)
      val hw = runInference(c)

      assert(hw.traces == exp.traces)
      assert(hw.outCounts == exp.outCounts)
      assert(hw.predClass == exp.predClass)
      assert(hw.activity == exp.activity)
    }
  }

  it should "break output spike-count ties in favor of the lowest class index" in {
    val cfg = NetConfig.tiny.copy(timesteps = 4)
    val thresholds = Seq(10, 10)
    val w0 = Seq.fill(cfg.fanOut(0), cfg.fanIn(0))(20)
    val w1 = (0 until cfg.fanOut(1)).map { o =>
      val v = if (o == 1 || o == 3) 20 else 0
      Seq.fill(cfg.fanIn(1))(v)
    }
    val weights = Seq(w0, w1)
    val pixels = Seq.fill(cfg.nIn)(255)

    test(new SnnCore(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg, weights)
      loadPixels(c, pixels)
      val exp = refForward(cfg, pixels, weights, thresholds)
      val hw = runInference(c)

      assert(hw.outCounts(1) == hw.outCounts(3) && hw.outCounts(1) > 0, s"expected positive tie, got ${hw.outCounts}")
      assert(exp.predClass == 1)
      assert(hw.predClass == 1)
      assert(hw.activity == exp.activity)
      assert(hw.traces == exp.traces)
    }
  }

  it should "integrate end-to-end with HostProtocol across distinct back-to-back images with TX backpressure" in {
    val cfg = NetConfig.tiny.copy(timesteps = 5)
    val thresholds = Seq(45, 50)
    val w0 = (0 until cfg.fanOut(0)).map { o =>
      (0 until cfg.fanIn(0)).map { i =>
        if (o < 4 && i < 8) 18 else if (o >= 4 && i >= 8) 18 else -4
      }
    }
    val w1 = Seq(
      Seq(2, 2, 2, 2, 2, 2, 2, 2),
      Seq(22, 22, 22, 22, -6, -6, -6, -6), // class 1
      Seq(-6, -6, -6, -6, 22, 22, 22, 22), // class 2
      Seq(0, 0, 0, 0, 0, 0, 0, 0)
    )
    val weights = Seq(w0, w1)
    val pixels1 = Seq.fill(8)(220) ++ Seq.fill(8)(20)
    val pixels2 = Seq.fill(8)(20) ++ Seq.fill(8)(220)

    val exp1 = refForward(cfg, pixels1, weights, thresholds)
    val exp2 = refForward(cfg, pixels2, weights, thresholds)
    assert(exp1.predClass == 1 && exp2.predClass == 2, s"expected classes 1 and 2, got ${exp1.predClass}, ${exp2.predClass}")

    test(new SnnProtoHarness(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      val wr = c.io.weightWr.get
      for (l <- 0 until cfg.numLayers) {
        for (o <- 0 until cfg.fanOut(l); i <- 0 until cfg.fanIn(l)) {
          wr.valid.poke(true.B)
          wr.bits.layer.poke(l.U)
          wr.bits.addr.poke((o * cfg.fanIn(l) + i).U)
          wr.bits.data.poke(weights(l)(o)(i).S)
          c.clock.step()
        }
      }
      wr.valid.poke(false.B)

      for ((pixels, exp) <- Seq((pixels1, exp1), (pixels2, exp2))) {
        for (b <- (0x01 +: pixels)) {
          c.io.rx.valid.poke(true.B)
          c.io.rx.bits.poke(b.U)
          c.clock.step()
        }
        c.io.rx.valid.poke(false.B)

        // Receive 10-byte response while applying TX backpressure (ready toggles every cycle).
        val resp = ArrayBuffer[Int]()
        var k = 0
        while (resp.length < 10 && k < 20000) {
          val ready = (k % 2) == 0
          c.io.tx.ready.poke(ready.B)
          if (ready && c.io.tx.valid.peek().litToBoolean) {
            resp += c.io.tx.bits.peek().litValue.toInt
          }
          c.clock.step()
          k += 1
        }
        c.io.tx.ready.poke(true.B)
        assert(resp.length == 10, s"expected 10 response bytes, got ${resp.length}")
        c.io.tx.valid.expect(false.B)

        val status = resp(0)
        val predClass = resp(1)
        val protoCycles = le32(resp.slice(2, 6).toSeq)
        val protoActivity = le32(resp.slice(6, 10).toSeq)
        val coreCycles = c.io.coreCycles.peek().litValue.toLong

        assert(status == 0x00, "status OK")
        assert(predClass == exp.predClass, "class")
        assert(protoActivity == exp.activity, "activity")
        assert(protoCycles > 0, "cycle count must be positive")
        assert(protoCycles == coreCycles, "HostProtocol and SnnCore cycle counts must match")
      }
    }
  }

  it should "load two's-complement int8 weights from .hex files and actually exercise extremes in both layers" in {
    val cfg = NetConfig.tiny.copy(layers = Seq(10, 6, 3), timesteps = 4)
    val thresholds = Seq(60, 45)
    val rng = new Random(2026)
    val w0 = (0 until cfg.fanOut(0)).map { o =>
      (0 until cfg.fanIn(0)).map { i =>
        if (o == 0 && i == 0) 127        // 0x7f
        else if (o == 0 && i == 1) -128  // 0x80
        else if (o == 1 && i == 0) -127  // 0x81
        else if (o == 1 && i == 1) -3    // 0xfd
        else if (o >= 2 && i < 4) 30
        else rng.nextInt(41) - 10
      }
    }
    val w1 = Seq(
      Seq(5, 5, 5, 5, 5, 5),
      Seq(0, 0, -5, -5, -5, -5),
      Seq(10, 10, 35, 35, 35, 35) // drives class 2
    )
    val weights = Seq(w0, w1)
    // Force pixels(0) and pixels(1) to 255 so i=0 and i=1 are guaranteed to spike on t=0.
    val pixels = Seq(255, 255, 255, 255) ++ Seq.fill(6)(rng.nextInt(256))
    val exp = refForward(cfg, pixels, weights, thresholds)

    // Non-degeneracy checks: extremes at i=0 and i=1 MUST be fetched, and output layer MUST fire class 2.
    assert(exp.inputSpikesByStep.head.contains(0) && exp.inputSpikesByStep.head.contains(1))
    assert(exp.activity > 0 && exp.outCounts.sum > 0 && exp.predClass == 2, s"got counts=${exp.outCounts}")

    val tmpDir: Path = Files.createTempDirectory("snn_hex_test")
    try {
      val hexFiles: Seq[Option[String]] = (0 until cfg.numLayers).map { l =>
        val p = tmpDir.resolve(s"snn_l${l + 1}_b0.hex")
        val lines = for (o <- 0 until cfg.fanOut(l); i <- 0 until cfg.fanIn(l))
          yield f"${weights(l)(o)(i) & 0xff}%02x"
        Files.write(p, (lines.mkString("\n") + "\n").getBytes(StandardCharsets.UTF_8))
        Some(p.toAbsolutePath.toString.replace('\\', '/'))
      }

      test(new SnnCore(cfg, weightInitFiles = hexFiles, thresholds = thresholds, enableWeightWrite = false)) { c =>
        c.clock.setTimeout(0)
        loadPixels(c, pixels)
        val hw = runInference(c)

        assert(hw.traces == exp.traces, "hex-loaded per-neuron trace mismatch")
        assert(hw.outCounts == exp.outCounts, "hex-loaded output spike counts mismatch")
        assert(hw.predClass == exp.predClass, "hex-loaded predicted class mismatch")
        assert(hw.activity == exp.activity, "hex-loaded activity mismatch")
      }
    } finally {
      deleteTempDir(tmpDir)
    }
  }

  it should "handle single-layer, 3-layer 10-class (result >= 8), non-power-of-two, and all-zero inputs" in {
    // 1) Single-layer non-power-of-two topology with timesteps = 1 and winning class 3
    val singleCfg = NetConfig.tiny.copy(layers = Seq(10, 5), timesteps = 1, snnThresholds = Seq(40))
    val singleWeights = Seq((0 until 5).map(o => Seq.fill(10)(if (o == 3) 20 else 2)))
    val singlePixels = Seq.fill(10)(220)
    val singleExp = refForward(singleCfg, singlePixels, singleWeights, Seq(40))
    assert(singleExp.predClass == 3 && singleExp.outCounts == Seq(0, 0, 0, 1, 0))

    test(new SnnCore(singleCfg, enableWeightWrite = true)) { c =>
      // Also exercises default thresholds = Seq.empty reading singleCfg.snnThresholds
      c.clock.setTimeout(0)
      loadWeights(c, singleCfg, singleWeights)
      loadPixels(c, singlePixels)
      val hw = runInference(c)
      assert(hw.traces == singleExp.traces)
      assert(hw.outCounts == singleExp.outCounts)
      assert(hw.predClass == singleExp.predClass)
      assert(hw.activity == singleExp.activity)
    }

    // 2) 3-layer, 10-class topology where class 9 (0b1001, exercising all 4 bits of io.result) wins
    val threeCfg = NetConfig.tiny.copy(
      layers = Seq(8, 6, 5, 10),
      timesteps = 3,
      snnThresholds = Seq.empty // exercises default fallback threshold 128 per layer
    )
    val w0 = Seq.fill(6, 8)(40)
    val w1 = Seq.fill(5, 6)(40)
    val w2 = (0 until 10).map(o => Seq.fill(5)(if (o == 9) 50 else if (o == 4) 10 else 0))
    val threeWeights = Seq(w0, w1, w2)
    val threePixels = Seq.fill(8)(240)
    val threeExp = refForward(threeCfg, threePixels, threeWeights, Seq(128, 128, 128))
    assert(threeExp.predClass == 9 && threeExp.outCounts(9) > 0, s"expected class 9, got ${threeExp.outCounts}")

    test(new SnnCore(threeCfg, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, threeCfg, threeWeights)
      loadPixels(c, threePixels)
      val hw = runInference(c)
      assert(hw.traces == threeExp.traces)
      assert(hw.outCounts == threeExp.outCounts)
      assert(hw.predClass == 9)
      assert(hw.activity == threeExp.activity)
    }

    // 3) All-zero pixels on a 2-layer non-power-of-two topology -> zero activity, class 0
    val zeroCfg = NetConfig.tiny.copy(layers = Seq(10, 6, 3), timesteps = 3)
    val zeroWeights = Seq(Seq.fill(6, 10)(50), Seq.fill(3, 6)(50))
    val zeroPixels = Seq.fill(10)(0)
    val zeroExp = refForward(zeroCfg, zeroPixels, zeroWeights, Seq(30, 30))

    test(new SnnCore(zeroCfg, thresholds = Seq(30, 30), enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, zeroCfg, zeroWeights)
      loadPixels(c, zeroPixels)
      val hw = runInference(c)
      assert(hw.activity == 0L)
      assert(hw.outCounts == Seq(0, 0, 0))
      assert(hw.predClass == 0)
      assert(hw.traces == zeroExp.traces)
    }
  }

  it should "support max timesteps = 64, leakShift = 0, and custom lfsrSeed (255 > 255 boundary)" in {
    // Seed 0x00FF -> initial lfsr[7:0] == 255, so pixel(0)=255 must NOT spike on t=0 (strict '>').
    val cfg = NetConfig(
      layers = Seq(4, 3, 2),
      weightBits = 8,
      activationBits = 8,
      numPe = 1,
      timesteps = 64,
      leakShift = 0,
      resetSubtract = true,
      lfsrSeed = 0x00FF,
      snnThresholds = Seq(20, 20)
    )
    val weights = Seq(
      Seq.fill(3, 4)(15),
      Seq(Seq(5, 5, 5), Seq(20, 20, 20))
    )
    val pixels = Seq(255, 255, 255, 255)
    val exp = refForward(cfg, pixels, weights, cfg.snnThresholds)
    assert(!exp.inputSpikesByStep.head.contains(0), "pixel=255 must not spike when lfsr[7:0]==255")
    assert(exp.outCounts(1) == 64 && exp.predClass == 1, s"expected 64 spikes for class 1, got ${exp.outCounts}")

    test(new SnnCore(cfg, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg, weights)
      loadPixels(c, pixels)
      val hw = runInference(c, maxCycles = 50000)
      assert(hw.traces == exp.traces)
      assert(hw.outCounts == exp.outCounts)
      assert(hw.predClass == 1)
      assert(hw.activity == exp.activity)
    }
  }

  it should "ignore pixel writes and start pulses while busy and hold outputs after a 1-cycle done pulse" in {
    val cfg = NetConfig.tiny.copy(timesteps = 3)
    val thresholds = Seq(35, 30)
    val rng = new Random(123)
    val weights = (0 until cfg.numLayers).map { l =>
      Seq.fill(cfg.fanOut(l), cfg.fanIn(l))(rng.nextInt(91) - 35)
    }
    val pixels = Seq.fill(cfg.nIn)(rng.nextInt(256))
    val exp = refForward(cfg, pixels, weights, thresholds)

    test(new SnnCore(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg, weights)
      loadPixels(c, pixels)

      // Assert pixel.valid (corrupted byte at addr 0) on the exact same cycle as start.
      c.io.pixel.valid.poke(true.B)
      c.io.pixel.bits.addr.poke(0.U)
      c.io.pixel.bits.data.poke(((pixels.head ^ 0xff) & 0xff).U)
      c.io.start.poke(true.B)
      c.clock.step()
      c.io.start.poke(false.B)
      c.io.pixel.valid.poke(false.B)

      val traces1 = ArrayBuffer[TraceEntry]()
      var doneSeen = 0
      var pred = -1
      var act = -1L
      var cyc1 = -1L
      var k = 0
      while (doneSeen == 0 && k < 20000) {
        c.io.busy.expect(true.B)
        // Drive spurious start & pixel writes both in sEncode (k < 5) and in sRunLayer (k == 20, 40).
        if (k < 5 || k == 20 || k == 40) {
          c.io.start.poke(true.B)
          c.io.pixel.valid.poke(true.B)
          c.io.pixel.bits.addr.poke((k % cfg.nIn).U)
          c.io.pixel.bits.data.poke(0.U)
        } else {
          c.io.start.poke(false.B)
          c.io.pixel.valid.poke(false.B)
        }
        if (c.debug.trace.valid.peek().litToBoolean) {
          val tb = c.debug.trace.bits
          traces1 += TraceEntry(
            tb.layer.peek().litValue.toInt,
            tb.timestep.peek().litValue.toInt,
            tb.neuron.peek().litValue.toInt,
            tb.vPost.peek().litValue.toInt,
            tb.fired.peek().litToBoolean
          )
        }
        if (c.io.done.peek().litToBoolean) {
          doneSeen += 1
          pred = c.io.result.peek().litValue.toInt
          act = c.io.activity.peek().litValue.toLong
          cyc1 = c.debug.cycles.peek().litValue.toLong
        }
        c.clock.step()
        k += 1
      }
      c.io.start.poke(false.B)
      c.io.pixel.valid.poke(false.B)

      assert(doneSeen == 1)
      assert(pred == exp.predClass)
      assert(act == exp.activity)
      assert(traces1.toSeq == exp.traces, "spurious start/pixel writes corrupted run 1 traces")
      assert(cyc1 == k.toLong, s"wall-clock cycles ($k) differed from debug.cycles ($cyc1)")

      // Verify done is strictly a 1-cycle pulse and outputs remain stable while idle.
      for (_ <- 0 until 3) {
        c.io.done.expect(false.B)
        c.io.busy.expect(false.B)
        c.io.result.expect(exp.predClass.U)
        c.io.activity.expect(exp.activity.U)
        c.clock.step()
      }

      // Clean re-run without reloading pixels: exact cycle match proves run 1 never restarted!
      val hw2 = runInference(c)
      assert(hw2.predClass == exp.predClass)
      assert(hw2.outCounts == exp.outCounts)
      assert(hw2.activity == exp.activity)
      assert(hw2.inSpikes == exp.inSpikes)
      assert(hw2.layerSpikes == exp.layerSpikes)
      assert(hw2.traces == exp.traces)
      assert(hw2.cycles == cyc1, s"run 1 ($cyc1) must match clean run 2 (${hw2.cycles}) cycles")
    }
  }

  it should "run AER event mode with sparse/empty timesteps, zero-event runs, exact spike counters, and bypass sEncode" in {
    val cfg = NetConfig.tiny.copy(timesteps = 6)
    val thresholds = Seq(45, 50)
    // First-half inputs drive hidden 0..3 -> class 2; second-half inputs drive hidden 4..7 -> class 3.
    val w0 = (0 until cfg.fanOut(0)).map { o =>
      (0 until cfg.fanIn(0)).map { i =>
        if (o < 4 && i < 8) 18 else if (o >= 4 && i >= 8) 18 else -4
      }
    }
    val w1 = Seq(
      Seq(2, 2, 2, 2, 2, 2, 2, 2),
      Seq(4, 4, 4, 4, 0, 0, 0, 0),
      Seq(22, 22, 22, 22, -6, -6, -6, -6), // class 2
      Seq(-6, -6, -6, -6, 22, 22, 22, 22)  // class 3
    )
    val weights = Seq(w0, w1)

    // Stream 1: events only at t=1 and t=4 (t=0,2,3,5 empty) -> class 2
    val events1 = Seq(
      encodeEvent(1, 0), encodeEvent(1, 1), encodeEvent(1, 2),
      encodeEvent(4, 0), encodeEvent(4, 3), encodeEvent(4, 4)
    )
    // Stream 2: events only at t=0, t=2, t=5 (t=1,3,4 empty) -> class 3
    val events2 = Seq(
      encodeEvent(0, 8), encodeEvent(0, 9), encodeEvent(0, 10),
      encodeEvent(2, 11), encodeEvent(2, 12), encodeEvent(2, 13),
      encodeEvent(5, 14), encodeEvent(5, 15), encodeEvent(5, 8)
    )
    val eventsEmpty = Seq.empty[Int]

    val exp1 = refForwardEvents(cfg, events1, weights, thresholds)
    val exp2 = refForwardEvents(cfg, events2, weights, thresholds)
    val expEmpty = refForwardEvents(cfg, eventsEmpty, weights, thresholds)
    val zeroPixels = Seq.fill(cfg.nIn)(0)
    val expZeroImg = refForward(cfg, zeroPixels, weights, thresholds)

    assert(exp1.predClass == 2 && exp2.predClass == 3, s"expected classes 2 and 3, got ${exp1.predClass}, ${exp2.predClass}")
    assert(exp1.inSpikes == 6L && exp2.inSpikes == 9L)
    assert(exp1.layerSpikes.forall(_ > 0) && exp2.layerSpikes.forall(_ > 0))
    assert(expEmpty.activity == 0L && expEmpty.inSpikes == 0L && expEmpty.layerSpikes == Seq(0L, 0L))

    test(new SnnCore(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg, weights)

      // 1) Sparse AER stream 1 -> class 2
      loadEvents(c, events1)
      val hw1 = runInference(c, useEvents = true)
      assert(hw1.traces == exp1.traces, "AER stream 1 traces mismatch")
      assert(hw1.outCounts == exp1.outCounts)
      assert(hw1.predClass == 2)
      assert(hw1.activity == exp1.activity)
      assert(hw1.inSpikes == exp1.inSpikes)
      assert(hw1.layerSpikes == exp1.layerSpikes)

      // 2) Back-to-back sparse AER stream 2 -> class 3
      loadEvents(c, events2)
      val hw2 = runInference(c, useEvents = true)
      assert(hw2.traces == exp2.traces, "AER stream 2 traces mismatch")
      assert(hw2.outCounts == exp2.outCounts)
      assert(hw2.predClass == 3)
      assert(hw2.activity == exp2.activity)
      assert(hw2.inSpikes == exp2.inSpikes)
      assert(hw2.layerSpikes == exp2.layerSpikes)

      // 3) Back-to-back zero-event AER run (count = 0, no loadEvents call) -> 0 activity, proves evWrCount reset
      val hwEmpty = runInference(c, useEvents = true)
      assert(hwEmpty.traces == expEmpty.traces)
      assert(hwEmpty.outCounts == Seq(0, 0, 0, 0))
      assert(hwEmpty.predClass == 0)
      assert(hwEmpty.activity == 0L)
      assert(hwEmpty.inSpikes == 0L)
      assert(hwEmpty.layerSpikes == Seq(0L, 0L))

      // 4) Compare against all-zero rate-coded image: bypassing sEncode saves exactly timesteps * nIn cycles!
      loadPixels(c, zeroPixels)
      val hwZeroImg = runInference(c, useEvents = false)
      assert(hwZeroImg.activity == 0L && hwZeroImg.traces == expZeroImg.traces)
      assert(
        hwZeroImg.cycles - hwEmpty.cycles == cfg.timesteps.toLong * cfg.nIn,
        s"expected AER count=0 to save ${cfg.timesteps * cfg.nIn} encode cycles (img=${hwZeroImg.cycles}, aer=${hwEmpty.cycles})"
      )

      // 5) Compare sparse AER (class 2) against rate-coded image (class 2): AER takes far fewer cycles!
      val imgClass2 = Seq.fill(8)(220) ++ Seq.fill(8)(20)
      loadPixels(c, imgClass2)
      val hwImg2 = runInference(c, useEvents = false)
      assert(hwImg2.predClass == 2)
      assert(
        hw1.cycles < hwImg2.cycles,
        s"sparse AER (${hw1.cycles}) should be faster than rate-coded image (${hwImg2.cycles})"
      )
    }
  }

  it should "cleanly alternate between image mode and AER event mode without cross-contamination" in {
    val cfg = NetConfig.tiny.copy(timesteps = 5)
    val thresholds = Seq(45, 50)
    val w0 = (0 until cfg.fanOut(0)).map { o =>
      (0 until cfg.fanIn(0)).map { i =>
        if (o < 4 && i < 8) 18 else if (o >= 4 && i >= 8) 18 else -4
      }
    }
    val w1 = Seq(
      Seq(0, 0, 0, 0, 0, 0, 0, 0),
      Seq(2, 2, 2, 2, 2, 2, 2, 2),
      Seq(22, 22, 22, 22, -6, -6, -6, -6), // class 2
      Seq(-6, -6, -6, -6, 22, 22, 22, 22)  // class 3
    )
    val weights = Seq(w0, w1)
    val pixelsClass2 = Seq.fill(8)(220) ++ Seq.fill(8)(15)
    val eventsClass3 = Seq(
      encodeEvent(0, 8), encodeEvent(0, 9), encodeEvent(0, 10),
      encodeEvent(3, 12), encodeEvent(3, 13), encodeEvent(3, 14)
    )
    val eventsClass2 = Seq(
      encodeEvent(1, 0), encodeEvent(1, 1), encodeEvent(1, 2),
      encodeEvent(4, 3), encodeEvent(4, 4), encodeEvent(4, 5)
    )

    val expImg = refForward(cfg, pixelsClass2, weights, thresholds)
    val expAer3 = refForwardEvents(cfg, eventsClass3, weights, thresholds)
    val expAer2 = refForwardEvents(cfg, eventsClass2, weights, thresholds)
    assert(expImg.predClass == 2 && expAer3.predClass == 3 && expAer2.predClass == 2)

    test(new SnnCore(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg, weights)

      // 1) Image mode -> class 2
      loadPixels(c, pixelsClass2)
      val hwImg1 = runInference(c, useEvents = false)
      assert(hwImg1.predClass == 2 && hwImg1.traces == expImg.traces && hwImg1.activity == expImg.activity)
      assert(hwImg1.inSpikes == expImg.inSpikes && hwImg1.layerSpikes == expImg.layerSpikes)

      // 2) AER mode -> class 3
      loadEvents(c, eventsClass3)
      val hwAer3 = runInference(c, useEvents = true)
      assert(hwAer3.predClass == 3 && hwAer3.traces == expAer3.traces && hwAer3.activity == expAer3.activity)
      assert(hwAer3.inSpikes == expAer3.inSpikes && hwAer3.layerSpikes == expAer3.layerSpikes)

      // 3) Image mode again WITHOUT reloading pixels -> bit-exact match (proves LFSR reset & pixelRam intact)
      val hwImg2 = runInference(c, useEvents = false)
      assert(hwImg2 == hwImg1, "image mode after AER must reproduce identical traces, counters, and cycles")

      // 4) Empty AER run -> 0 activity (no stale events from run 2)
      val hwEmpty = runInference(c, useEvents = true)
      assert(hwEmpty.activity == 0L && hwEmpty.inSpikes == 0L && hwEmpty.layerSpikes == Seq(0L, 0L))

      // 5) AER mode -> class 2
      loadEvents(c, eventsClass2)
      val hwAer2 = runInference(c, useEvents = true)
      assert(hwAer2.predClass == 2 && hwAer2.traces == expAer2.traces && hwAer2.activity == expAer2.activity)
      assert(hwAer2.inSpikes == expAer2.inSpikes && hwAer2.layerSpikes == expAer2.layerSpikes)
    }
  }

  it should "guard AER out-of-range addr/ts, per-step overflow, maxEvents saturation, and spurious event writes while busy" in {
    // A) Non-power-of-two nIn=10, timesteps=4, small maxEvents=8: filter invalid addr/ts and drain on saturation.
    val cfgA = NetConfig.tiny.copy(layers = Seq(10, 6, 3), timesteps = 4)
    val thrA = Seq(35, 35)
    val wA0 = (0 until 6).map(o => (0 until 10).map(i => if (i < 5) 15 else 10))
    val wA1 = Seq(
      Seq(5, 5, 5, 5, 5, 5),
      Seq(2, 2, 2, 2, 2, 2),
      Seq(20, 20, 20, 20, 20, 20)
    )
    val weightsA = Seq(wA0, wA1)

    // Mix valid events with out-of-range addr (>= 10) and out-of-range ts (>= 4).
    // Invalid events must be dropped at ingestion without consuming any of the 8 buffer slots.
    val mixedEvents = Seq(
      encodeEvent(0, 10),   // invalid addr == nIn
      encodeEvent(0, 1023), // invalid max 10-bit addr
      encodeEvent(0, 0),    // valid #1
      encodeEvent(4, 1),    // invalid ts == timesteps
      encodeEvent(63, 2),   // invalid max 6-bit ts
      encodeEvent(0, 1),    // valid #2
      encodeEvent(0, 2),    // valid #3
      encodeEvent(2, 15),   // invalid addr
      encodeEvent(2, 3),    // valid #4
      encodeEvent(2, 4),    // valid #5
      encodeEvent(3, 5),    // valid #6
      encodeEvent(3, 6),    // valid #7
      encodeEvent(3, 9)     // valid #8 (exact capacity)
    )
    val expMixed = refForwardEvents(cfgA, mixedEvents, weightsA, thrA, maxEvents = 8)
    assert(expMixed.inSpikes == 8L && expMixed.predClass == 2)

    // Oversized stream: 12 valid events with maxEvents=8 -> ready stays high (no deadlock), first 8 processed.
    val oversizedEvents = (0 until 12).map(k => encodeEvent(k / 3, k % 10))
    val expOversized = refForwardEvents(cfgA, oversizedEvents, weightsA, thrA, maxEvents = 8)
    assert(expOversized.inSpikes == 8L)

    test(new SnnCore(cfgA, thresholds = thrA, enableWeightWrite = true, maxEvents = 8)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfgA, weightsA)

      loadEvents(c, mixedEvents)
      val hwMixed = runInference(c, useEvents = true)
      assert(hwMixed.traces == expMixed.traces)
      assert(hwMixed.activity == expMixed.activity)
      assert(hwMixed.inSpikes == 8L)
      assert(hwMixed.layerSpikes == expMixed.layerSpikes)
      assert(hwMixed.predClass == expMixed.predClass)

      // loadEvents asserts io.event.ready == true on every beat, proving no stall on overflow.
      loadEvents(c, oversizedEvents)
      val hwOver = runInference(c, useEvents = true)
      assert(hwOver.traces == expOversized.traces)
      assert(hwOver.activity == expOversized.activity)
      assert(hwOver.inSpikes == 8L)
      assert(hwOver.layerSpikes == expOversized.layerSpikes)
      assert(hwOver.predClass == expOversized.predClass)
    }

    // B) Per-step overflow (>= nIn events in a single timestep) on small nIn=4:
    // 6 valid events at t=0 (capped at 4) + 2 valid events at t=1 -> total 6 input spikes, no corruption of t=1.
    val cfgB = NetConfig.tiny.copy(layers = Seq(4, 3, 2), timesteps = 2)
    val thrB = Seq(25, 25)
    val weightsB = Seq(
      Seq.fill(3, 4)(10),
      Seq(Seq(5, 5, 5), Seq(20, 20, 20))
    )
    val perStepOverflowEvents = Seq(
      encodeEvent(0, 0), encodeEvent(0, 1), encodeEvent(0, 2), encodeEvent(0, 3),
      encodeEvent(0, 0), encodeEvent(0, 1), // overflow at t=0 -> must be dropped cleanly
      encodeEvent(1, 2), encodeEvent(1, 3)  // t=1 -> must still be processed!
    )
    val expB = refForwardEvents(cfgB, perStepOverflowEvents, weightsB, thrB, maxEvents = 16)
    assert(expB.inputSpikesByStep == Seq(Seq(0, 1, 2, 3), Seq(2, 3)))
    assert(expB.inSpikes == 6L && expB.predClass == 1)

    test(new SnnCore(cfgB, thresholds = thrB, enableWeightWrite = true, maxEvents = 16)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfgB, weightsB)
      loadEvents(c, perStepOverflowEvents)
      val hwB = runInference(c, useEvents = true)
      assert(hwB.traces == expB.traces)
      assert(hwB.activity == expB.activity)
      assert(hwB.inSpikes == 6L)
      assert(hwB.layerSpikes == expB.layerSpikes)
      assert(hwB.predClass == 1)
    }

    // C) Simultaneous io.event.valid + io.start, spurious io.event.valid & useEvents toggle while busy,
    // and max timestep = 63 (6-bit boundary).
    val cfgC = NetConfig.tiny.copy(layers = Seq(4, 3, 2), timesteps = 64)
    val thrC = Seq(20, 20)
    val weightsC = Seq(
      Seq.fill(3, 4)(12),
      Seq(Seq(2, 2, 2), Seq(15, 15, 15))
    )
    val eventsC = Seq(
      encodeEvent(0, 0), encodeEvent(0, 1),
      encodeEvent(63, 2), encodeEvent(63, 3) // exercises max 6-bit timestep 63
    )
    val expC = refForwardEvents(cfgC, eventsC, weightsC, thrC)
    assert(expC.inSpikes == 4L && expC.predClass == 1)
    assert(
      expC.traces.exists(tr => tr.layer == 1 && tr.timestep == 63 && tr.neuron == 1 && tr.fired),
      "output neuron 1 must fire on max 6-bit timestep 63"
    )

    test(new SnnCore(cfgC, thresholds = thrC, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfgC, weightsC)
      loadEvents(c, eventsC)

      // Assert simultaneous io.event.valid + io.start with useEvents=true; ready must be low.
      c.io.event.valid.poke(true.B)
      c.io.event.bits.poke(encodeEvent(0, 3).U)
      c.io.useEvents.poke(true.B)
      c.io.start.poke(true.B)
      c.io.event.ready.expect(false.B)
      c.clock.step()
      c.io.start.poke(false.B)
      c.io.event.valid.poke(false.B)

      val traces = ArrayBuffer[TraceEntry]()
      var done = false
      var k = 0
      var pred = -1
      var act = -1L
      var inSpk = -1L
      var layerSpk = Seq.empty[Long]
      var cyc = -1L
      while (!done && k < 50000) {
        c.io.busy.expect(true.B)
        c.io.event.ready.expect(false.B)
        // Drive spurious events and flip useEvents while busy.
        if (k < 4 || k == 15 || k == 50) {
          c.io.event.valid.poke(true.B)
          c.io.event.bits.poke(encodeEvent(1, 0).U)
          c.io.useEvents.poke(false.B)
        } else {
          c.io.event.valid.poke(false.B)
          c.io.useEvents.poke(true.B)
        }
        if (c.debug.trace.valid.peek().litToBoolean) {
          val tb = c.debug.trace.bits
          traces += TraceEntry(
            tb.layer.peek().litValue.toInt,
            tb.timestep.peek().litValue.toInt,
            tb.neuron.peek().litValue.toInt,
            tb.vPost.peek().litValue.toInt,
            tb.fired.peek().litToBoolean
          )
        }
        if (c.io.done.peek().litToBoolean) {
          done = true
          pred = c.io.result.peek().litValue.toInt
          act = c.io.activity.peek().litValue.toLong
          inSpk = c.debug.inSpikes.peek().litValue.toLong
          layerSpk = (0 until cfgC.numLayers).map(l => c.debug.layerSpikes(l).peek().litValue.toLong)
          cyc = c.debug.cycles.peek().litValue.toLong
        }
        c.clock.step()
        k += 1
      }
      c.io.event.valid.poke(false.B)
      assert(done)
      assert(pred == expC.predClass)
      assert(act == expC.activity)
      assert(inSpk == expC.inSpikes)
      assert(layerSpk == expC.layerSpikes)
      assert(traces.toSeq == expC.traces)
      assert(cyc == k.toLong)

      // Back in idle: ready returns high, and spurious events while busy must NOT have entered eventRam.
      c.io.event.ready.expect(true.B)
      val hwFollowup = runInference(c, useEvents = true)
      assert(hwFollowup.activity == 0L && hwFollowup.inSpikes == 0L && hwFollowup.layerSpikes == Seq(0L, 0L))

      // Stray events loaded before an image-mode run must be cleared on image start (not leak into a later AER run).
      loadEvents(c, Seq(encodeEvent(0, 0), encodeEvent(0, 1)))
      loadPixels(c, Seq.fill(cfgC.nIn)(0))
      val hwImgZero = runInference(c, useEvents = false)
      assert(hwImgZero.activity == 0L && hwImgZero.inSpikes == 0L)
      val hwAerAfterImg = runInference(c, useEvents = true)
      assert(hwAerAfterImg.activity == 0L && hwAerAfterImg.inSpikes == 0L)
    }

    // D) Unsorted / stale evTs < t events (both mid-stream and at the final slot) are safely skipped.
    val cfgD = NetConfig.tiny.copy(layers = Seq(4, 3, 2), timesteps = 4)
    val weightsD = Seq(Seq.fill(3, 4)(15), Seq(Seq(5, 5, 5), Seq(20, 20, 20)))
    val thrD = Seq(15, 15)
    val unsortedEvents = Seq(
      encodeEvent(2, 0), // matched at t=2
      encodeEvent(0, 1), // stale (0 < 2) mid-stream -> skipped
      encodeEvent(2, 2), // matched at t=2
      encodeEvent(1, 3)  // stale (1 < 2) at final slot -> skipped cleanly
    )
    val expD = refForwardEvents(cfgD, unsortedEvents, weightsD, thrD)
    assert(expD.inSpikes == 2L && expD.predClass == 1)

    test(new SnnCore(cfgD, thresholds = thrD, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfgD, weightsD)
      loadEvents(c, unsortedEvents)
      val hwD = runInference(c, useEvents = true)
      assert(hwD.traces == expD.traces)
      assert(hwD.outCounts == expD.outCounts)
      assert(hwD.predClass == expD.predClass)
      assert(hwD.activity == expD.activity)
      assert(hwD.inSpikes == expD.inSpikes)
      assert(hwD.layerSpikes == expD.layerSpikes)
    }

    // E) Constructor guards for AER parameters (10-bit event addr max 1024, maxEvents > 1).
    assertThrows[IllegalArgumentException] {
      test(new SnnCore(NetConfig.tiny.copy(layers = Seq(1025, 4)), enableWeightWrite = false)) { _ => }
    }
    assertThrows[IllegalArgumentException] {
      test(new SnnCore(NetConfig.tiny, maxEvents = 1, enableWeightWrite = false)) { _ => }
    }
  }

  it should "integrate end-to-end with HostProtocol for 0x02 AER (count=0, sparse, interleaved 0x01, and overflow)" in {
    val cfg = NetConfig.tiny.copy(timesteps = 5)
    val thresholds = Seq(45, 50)
    val w0 = (0 until cfg.fanOut(0)).map { o =>
      (0 until cfg.fanIn(0)).map { i =>
        if (o < 4 && i < 8) 18 else if (o >= 4 && i >= 8) 18 else -4
      }
    }
    val w1 = Seq(
      Seq(0, 0, 0, 0, 0, 0, 0, 0),
      Seq(4, 4, 4, 4, 0, 0, 0, 0),
      Seq(22, 22, 22, 22, -6, -6, -6, -6), // class 2
      Seq(-6, -6, -6, -6, 22, 22, 22, 22)  // class 3
    )
    val weights = Seq(w0, w1)

    val eventsClass2 = Seq(
      encodeEvent(1, 0), encodeEvent(1, 1), encodeEvent(1, 2),
      encodeEvent(3, 3), encodeEvent(3, 4), encodeEvent(3, 5)
    )
    val pixelsClass3 = Seq.fill(8)(15) ++ Seq.fill(8)(220)
    val eventsClass3 = Seq(
      encodeEvent(0, 8), encodeEvent(0, 9), encodeEvent(0, 10),
      encodeEvent(4, 11), encodeEvent(4, 12), encodeEvent(4, 13)
    )

    val expZero = refForwardEvents(cfg, Seq.empty, weights, thresholds)
    val expAer2 = refForwardEvents(cfg, eventsClass2, weights, thresholds)
    val expImg3 = refForward(cfg, pixelsClass3, weights, thresholds)
    val expAer3 = refForwardEvents(cfg, eventsClass3, weights, thresholds)
    assert(expAer2.predClass == 2 && expImg3.predClass == 3 && expAer3.predClass == 3)

    test(new SnnProtoHarness(cfg, thresholds = thresholds, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadProtoWeights(c, weights)

      // 1) 0x02 with count = 0 under TX backpressure
      val r0 = sendEvents(c, Seq.empty, txBackpressure = true)
      assert(r0.status == 0x00)
      assert(r0.predClass == expZero.predClass)
      assert(r0.protoActivity == 0L)
      assert(r0.inSpikes == 0L && r0.layerSpikes == Seq(0L, 0L))
      assert(r0.protoCycles > 0 && r0.protoCycles == r0.coreCycles)

      // 2) 0x02 sparse multi-timestep events -> class 2 under TX backpressure
      val r1 = sendEvents(c, eventsClass2, txBackpressure = true)
      assert(r1.status == 0x00)
      assert(r1.predClass == 2)
      assert(r1.protoActivity == expAer2.activity)
      assert(r1.inSpikes == expAer2.inSpikes && r1.layerSpikes == expAer2.layerSpikes)
      assert(r1.protoCycles > 0 && r1.protoCycles == r1.coreCycles)

      // 3) Interleaved 0x01 image -> class 3 under TX backpressure
      val r2 = sendImage(c, pixelsClass3, txBackpressure = true)
      assert(r2.status == 0x00)
      assert(r2.predClass == 3)
      assert(r2.protoActivity == expImg3.activity)
      assert(r2.inSpikes == expImg3.inSpikes && r2.layerSpikes == expImg3.layerSpikes)
      assert(r2.protoCycles > 0 && r2.protoCycles == r2.coreCycles)
      assert(r1.protoCycles < r2.protoCycles, "sparse AER inference must take fewer cycles than rate-coded image")

      // 4) Back to 0x02 sparse events -> class 3 under TX backpressure
      val r3 = sendEvents(c, eventsClass3, txBackpressure = true)
      assert(r3.status == 0x00)
      assert(r3.predClass == 3)
      assert(r3.protoActivity == expAer3.activity)
      assert(r3.inSpikes == expAer3.inSpikes && r3.layerSpikes == expAer3.layerSpikes)
      assert(r3.protoCycles > 0 && r3.protoCycles == r3.coreCycles)
    }

    // 5) Oversized 0x02 stream through HostProtocol (count=24 > evQ depth 16 AND > maxEvents=8): must not deadlock!
    val overflowEvents = (0 until 24).map(k => encodeEvent(k / 5, k % 8))
    val expOver = refForwardEvents(cfg, overflowEvents, weights, thresholds, maxEvents = 8)
    assert(expOver.predClass == 2 && expOver.inSpikes == 8L && expOver.activity > 0)
    test(new SnnProtoHarness(cfg, thresholds = thresholds, enableWeightWrite = true, maxEvents = 8)) { c =>
      c.clock.setTimeout(0)
      loadProtoWeights(c, weights)
      val rOver = sendEvents(c, overflowEvents, txBackpressure = true)
      assert(rOver.status == 0x00)
      assert(rOver.predClass == expOver.predClass)
      assert(rOver.protoActivity == expOver.activity)
      assert(rOver.inSpikes == expOver.inSpikes)
      assert(rOver.layerSpikes == expOver.layerSpikes)
      assert(rOver.protoCycles == rOver.coreCycles)
    }
  }

  "NetConfig and Top.resolveWeightFiles" should "validate parameters, load JSON, and resolve weight files" in {
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(snnThresholds = Seq(64)) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(snnThresholds = Seq(64, 64, 64)) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(timesteps = 0) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(timesteps = 65) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(layers = Seq(16), snnThresholds = Seq.empty) }

    assert(NetConfig.tiny.copy(snnThresholds = Seq.empty).snnThreshold(0) == 128)

    // Verify repo config/network.json parses cleanly
    val repoCfg = NetConfig.load()
    assert(repoCfg.layers == Seq(784, 128, 10))
    assert(repoCfg.lfsrSeed == 0xACE1)

    // Verify loading custom JSON with export.snn.threshold and reset = "zero"
    val tmpDir = Files.createTempDirectory("snn_cfg_test")
    try {
      val cfgFile = tmpDir.resolve("network.json")
      val json =
        """{
          |  "common": { "layers": [16, 8, 4], "weight_bits": 8, "activation_bits": 8, "num_pe": 1 },
          |  "snn": { "timesteps": 5, "leak_shift": 2, "reset": "zero", "lfsr_seed": 44257 },
          |  "export": { "snn": { "threshold": [90, 75] } }
          |}""".stripMargin
      Files.write(cfgFile, json.getBytes(StandardCharsets.UTF_8))
      val loaded = NetConfig.load(cfgFile.toString)
      assert(!loaded.resetSubtract)
      assert(loaded.snnThresholds == Seq(90, 75))
      assert(loaded.snnThreshold(0) == 90 && loaded.snnThreshold(1) == 75)

      // Top.resolveWeightFiles: 1) no files -> Seq(None, None)
      val emptyRes = Top.resolveWeightFiles("snn", loaded, tmpDir.toFile)
      assert(emptyRes == Seq(None, None))

      // 2) partial files -> throws IllegalArgumentException
      val f1 = tmpDir.resolve("snn_l1_b0.hex")
      Files.write(f1, "00\n".getBytes(StandardCharsets.UTF_8))
      assertThrows[IllegalArgumentException] {
        Top.resolveWeightFiles("snn", loaded, tmpDir.toFile)
      }

      // 3) all files present -> canonical forward-slash paths
      val f2 = tmpDir.resolve("snn_l2_b0.hex")
      Files.write(f2, "00\n".getBytes(StandardCharsets.UTF_8))
      val fullRes = Top.resolveWeightFiles("snn", loaded, tmpDir.toFile)
      assert(fullRes.forall(_.isDefined))
      assert(fullRes(0).get.endsWith("/snn_l1_b0.hex"))
      assert(fullRes(1).get.endsWith("/snn_l2_b0.hex"))
    } finally {
      deleteTempDir(tmpDir)
    }
  }
}
