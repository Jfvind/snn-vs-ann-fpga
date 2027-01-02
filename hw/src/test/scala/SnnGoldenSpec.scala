import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.io.Source
import common._
import snn._
import top.{Board, Top}
import _root_.circt.stage.ChiselStage
import SnnTestUtils._

/** Issue #17: Bit-exact verification of SnnCore (LFSR image mode, AER event mode,
  * HostProtocol 0x01/0x02, multi-PE banked weights, and exported 784-128-10 weights)
  * against the Python golden model vectors and Scala reference model.
  */
class SnnGoldenSpec extends AnyFlatSpec with ChiselScalatestTester {

  private case class GoldenSample(
      label: Int,
      inputUint8: Seq[Int],
      eventsU16: Seq[Int],
      membranes: Seq[Seq[Seq[Int]]], // [layer][timestep][neuron]
      spikes: Seq[Seq[Seq[Int]]],    // [layer][timestep][neuron]
      spikeCounts: Seq[Int],
      pred: Int,
      activity: Long
  )

  private case class GoldenDataset(
      cfg: NetConfig,
      weights: Seq[Seq[Seq[Int]]], // [layer][out][in]
      samples: Seq[GoldenSample]
  )

  private def parseGoldenJson(j: ujson.Value, numPe: Int = 1): GoldenDataset = {
    val layers = j("layers").arr.map(_.num.toInt).toSeq
    val timesteps = j("timesteps").num.toInt
    val leakShift = j("leak_shift").num.toInt
    val resetSubtract = NetConfig.parseReset(j("reset").str)
    val lfsrSeed = j("lfsr_seed").num.toInt
    val thresholds = j("thresholds").arr.map(_.num.toInt).toSeq
    val cfg = NetConfig(
      layers = layers,
      weightBits = 8,
      activationBits = 8,
      numPe = numPe,
      timesteps = timesteps,
      leakShift = leakShift,
      resetSubtract = resetSubtract,
      lfsrSeed = lfsrSeed,
      snnThresholds = thresholds
    )
    val weights = j("weights_q").arr.map { layerArr =>
      layerArr.arr.map { rowArr =>
        rowArr.arr.map(_.num.toInt).toSeq
      }.toSeq
    }.toSeq
    val samples = j("samples").arr.map { s =>
      GoldenSample(
        label = s("label").num.toInt,
        inputUint8 = s("input_uint8").arr.map(_.num.toInt).toSeq,
        eventsU16 = s("events_u16").arr.map(_.num.toInt).toSeq,
        membranes = s("membranes").arr.map(_.arr.map(_.arr.map(_.num.toInt).toSeq).toSeq).toSeq,
        spikes = s("spikes").arr.map(_.arr.map(_.arr.map(_.num.toInt).toSeq).toSeq).toSeq,
        spikeCounts = s("spike_counts").arr.map(_.num.toInt).toSeq,
        pred = s("pred").num.toInt,
        activity = s("activity").num.toLong
      )
    }.toSeq
    GoldenDataset(cfg, weights, samples)
  }

  private def loadTinyVectors(numPe: Int = 1): GoldenDataset = {
    val stream = getClass.getResourceAsStream("/vectors/snn_tiny.json")
    assert(stream != null, "missing test resource /vectors/snn_tiny.json")
    val src = Source.fromInputStream(stream, "UTF-8")
    val j = try ujson.read(src.mkString) finally src.close()
    parseGoldenJson(j, numPe = numPe)
  }

  private def expectedTraces(cfg: NetConfig, s: GoldenSample): Seq[TraceEntry] =
    for {
      t <- 0 until cfg.timesteps
      l <- 0 until cfg.numLayers
      o <- 0 until cfg.fanOut(l)
    } yield TraceEntry(l, t, o, s.membranes(l)(t)(o), s.spikes(l)(t)(o) != 0)

  private def assertMatchesGolden(
      tag: String,
      cfg: NetConfig,
      sample: GoldenSample,
      hw: HwResult
  ): Unit = {
    val expTraces = expectedTraces(cfg, sample)
    assert(
      hw.traces.length == expTraces.length,
      s"$tag: trace count ${hw.traces.length} != expected ${expTraces.length}"
    )
    hw.traces.zip(expTraces).zipWithIndex.foreach { case ((got, exp), idx) =>
      assert(got == exp, s"$tag: trace mismatch at index $idx: got $got, expected $exp")
    }
    assert(hw.outCounts == sample.spikeCounts, s"$tag: spike_counts ${hw.outCounts} != ${sample.spikeCounts}")
    assert(hw.predClass == sample.pred, s"$tag: pred ${hw.predClass} != ${sample.pred}")
    assert(hw.activity == sample.activity, s"$tag: activity ${hw.activity} != ${sample.activity}")
  }

  /** Export quantized int weights into banked two's-complement .hex files matching docs/spec.md & sw/common/export.py. */
  private def exportBankedHex(
      weights: Seq[Seq[Seq[Int]]],
      dir: Path,
      net: String,
      numPe: Int,
      weightBits: Int = 8
  ): Unit = {
    val mask = (1 << weightBits) - 1
    val hexDigits = (weightBits + 3) / 4
    val fmt = s"%0${hexDigits}x"
    for ((wLayer, l) <- weights.zipWithIndex) {
      val fanOut = wLayer.length
      for (bank <- 0 until numPe) {
        val lines = for {
          o <- bank until fanOut by numPe
          w <- wLayer(o)
        } yield fmt.format(w & mask)
        val p = dir.resolve(s"${net}_l${l + 1}_b$bank.hex")
        val content = if (lines.nonEmpty) lines.mkString("\n") + "\n" else ""
        Files.write(p, content.getBytes(StandardCharsets.UTF_8))
      }
    }
  }

  /** Parse banked two's-complement .hex files back into [layer][out][in] signed ints. */
  private def readBankedHex(cfg: NetConfig, hexFiles: Seq[Seq[Option[String]]]): Seq[Seq[Seq[Int]]] = {
    val signBit = 1 << (cfg.weightBits - 1)
    val modulus = 1 << cfg.weightBits
    (0 until cfg.numLayers).map { l =>
      val fanOut = cfg.fanOut(l)
      val fanIn = cfg.fanIn(l)
      val effPe = cfg.effPe(l)
      val mat = Array.ofDim[Int](fanOut, fanIn)
      for (bank <- 0 until effPe) {
        val path = hexFiles(l)(bank).getOrElse(fail(s"missing hex file for layer $l bank $bank"))
        val src = Source.fromFile(path, "UTF-8")
        val tokens = try src.getLines().map(_.trim).filter(_.nonEmpty).toIndexedSeq finally src.close()
        val expNeurons = (fanOut - 1 - bank) / effPe + 1
        assert(
          tokens.length == expNeurons * fanIn,
          s"$path: expected ${expNeurons * fanIn} entries, got ${tokens.length}"
        )
        var k = 0
        for (o <- bank until fanOut by effPe; i <- 0 until fanIn) {
          val raw = Integer.parseInt(tokens(k), 16)
          mat(o)(i) = if ((raw & signBit) != 0) raw - modulus else raw
          k += 1
        }
      }
      mat.map(_.toSeq).toSeq
    }
  }

  private def deleteTempDir(dir: Path): Unit = {
    val stream = Files.list(dir)
    try stream.forEach(Files.deleteIfExists)
    finally stream.close()
    Files.deleteIfExists(dir)
  }

  "SnnCore" should "match snn_tiny.json golden vectors bit-for-bit in both LFSR image and AER event modes" in {
    val ds = loadTinyVectors(numPe = 1)
    assert(ds.samples.nonEmpty)

    test(new SnnCore(ds.cfg, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, ds.cfg, ds.weights)

      for ((sample, idx) <- ds.samples.zipWithIndex) {
        // 1) LFSR rate-coded image mode (useEvents = false)
        loadPixels(c, sample.inputUint8)
        val hwImg = runInference(c, useEvents = false)
        assertMatchesGolden(s"tiny-img[$idx]", ds.cfg, sample, hwImg)

        // 2) AER event mode (useEvents = true) using events_u16
        loadEvents(c, sample.eventsU16)
        val hwAer = runInference(c, useEvents = true)
        assertMatchesGolden(s"tiny-aer[$idx]", ds.cfg, sample, hwAer)

        // AER bypasses pixel LFSR encoding, so cycle count is strictly lower than LFSR mode
        assert(
          hwAer.cycles < hwImg.cycles,
          s"sample $idx: AER cycles (${hwAer.cycles}) should be < LFSR cycles (${hwImg.cycles})"
        )
      }
    }
  }

  it should "match snn_tiny.json end-to-end through HostProtocol for both 0x01 images and 0x02 events" in {
    val ds = loadTinyVectors(numPe = 1)

    test(new SnnProtoHarness(ds.cfg, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadProtoWeights(c, ds.weights)

      for ((sample, idx) <- ds.samples.zipWithIndex) {
        val rImg = sendImage(c, sample.inputUint8, txBackpressure = true)
        assert(rImg.status == 0x00, s"proto-0x01[$idx]: status")
        assert(rImg.predClass == sample.pred, s"proto-0x01[$idx]: pred")
        assert(rImg.protoActivity == sample.activity, s"proto-0x01[$idx]: activity")
        assert(rImg.protoCycles > 0 && rImg.protoCycles == rImg.coreCycles, s"proto-0x01[$idx]: cycles")

        val rAer = sendEvents(c, sample.eventsU16, txBackpressure = true)
        assert(rAer.status == 0x00, s"proto-0x02[$idx]: status")
        assert(rAer.predClass == sample.pred, s"proto-0x02[$idx]: pred")
        assert(rAer.protoActivity == sample.activity, s"proto-0x02[$idx]: activity")
        assert(rAer.protoCycles > 0 && rAer.protoCycles == rAer.coreCycles, s"proto-0x02[$idx]: cycles")
        assert(rAer.protoCycles < rImg.protoCycles, s"proto[$idx]: AER should run faster than 0x01")
      }
    }
  }

  it should "match snn_tiny.json bit-for-bit with multi-PE (num_pe = 2 and 3) banked .hex files and achieve speedup" in {
    val ds1 = loadTinyVectors(numPe = 1)

    def runWithBankedHex(numPe: Int): (Seq[Long], Seq[Long]) = {
      val cfg = ds1.cfg.copy(numPe = numPe)
      val tmpDir = Files.createTempDirectory(s"snn_pe${numPe}_hex")
      try {
        exportBankedHex(ds1.weights, tmpDir, "snn", numPe = numPe, weightBits = cfg.weightBits)
        val hexFiles = Top.resolveWeightFiles("snn", cfg, tmpDir.toFile)
        assert(hexFiles.length == cfg.numLayers)
        for (l <- 0 until cfg.numLayers) {
          assert(hexFiles(l).length == cfg.effPe(l))
          assert(hexFiles(l).forall(_.isDefined))
        }

        val imgCycles = scala.collection.mutable.ArrayBuffer[Long]()
        val aerCycles = scala.collection.mutable.ArrayBuffer[Long]()

        test(new SnnCore(cfg, weightInitFiles = hexFiles, enableWeightWrite = false)) { c =>
          c.clock.setTimeout(0)
          for ((sample, idx) <- ds1.samples.zipWithIndex) {
            loadPixels(c, sample.inputUint8)
            val hwImg = runInference(c, useEvents = false)
            assertMatchesGolden(s"pe$numPe-img[$idx]", cfg, sample, hwImg)
            imgCycles += hwImg.cycles

            loadEvents(c, sample.eventsU16)
            val hwAer = runInference(c, useEvents = true)
            assertMatchesGolden(s"pe$numPe-aer[$idx]", cfg, sample, hwAer)
            aerCycles += hwAer.cycles
          }
        }
        (imgCycles.toSeq, aerCycles.toSeq)
      } finally {
        deleteTempDir(tmpDir)
      }
    }

    val (imgCyc1, aerCyc1) = runWithBankedHex(1)
    val (imgCyc2, aerCyc2) = runWithBankedHex(2)
    val (imgCyc3, aerCyc3) = runWithBankedHex(3)

    for (idx <- ds1.samples.indices) {
      assert(
        imgCyc2(idx) < imgCyc1(idx),
        s"sample $idx: num_pe=2 img cycles (${imgCyc2(idx)}) must be < num_pe=1 (${imgCyc1(idx)})"
      )
      assert(
        imgCyc3(idx) < imgCyc1(idx),
        s"sample $idx: num_pe=3 img cycles (${imgCyc3(idx)}) must be < num_pe=1 (${imgCyc1(idx)})"
      )
      assert(
        aerCyc2(idx) < aerCyc1(idx),
        s"sample $idx: num_pe=2 aer cycles (${aerCyc2(idx)}) must be < num_pe=1 (${aerCyc1(idx)})"
      )
      assert(
        aerCyc3(idx) < aerCyc1(idx),
        s"sample $idx: num_pe=3 aer cycles (${aerCyc3(idx)}) must be < num_pe=1 (${aerCyc1(idx)})"
      )
    }

    // Also verify runtime weight writes when num_pe > output fanOut (num_pe = 5 > fanOut(1) = 4 -> effPe = 4),
    // including defensive rejection of an out-of-range bank write (bank = 4 must NOT alias onto bank 0).
    val cfg5 = ds1.cfg.copy(numPe = 5)
    test(new SnnCore(cfg5, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg5, ds1.weights)
      // Attempt out-of-range bank write on layer 1 (effPe = 4, bank 4 invalid) — must be ignored.
      val wr = c.weightWr.get
      wr.valid.poke(true.B)
      wr.bits.layer.poke(1.U)
      wr.bits.bank.poke(4.U)
      wr.bits.addr.poke(0.U)
      wr.bits.data.poke((-127).S)
      c.clock.step()
      wr.valid.poke(false.B)

      val sample = ds1.samples.head
      loadPixels(c, sample.inputUint8)
      val hw = runInference(c, useEvents = false)
      assertMatchesGolden("pe5-runtime-img[0]", cfg5, sample, hw)
      assert(hw.cycles < imgCyc1.head)
    }
  }

  it should "handle zero-spike timesteps cleanly with non-dividing num_pe = 3 across partial final groups" in {
    val ds1 = loadTinyVectors(numPe = 1)
    // layers = [16, 8, 4], num_pe = 3 -> layer 0 has groups (3, 3, 2), layer 1 has groups (3, 1)
    val cfg3 = ds1.cfg.copy(numPe = 3)
    val zeroPixels = Seq.fill(cfg3.nIn)(0)
    // Interleaved active and empty AER timesteps: active at t=0 and t=3, empty (0 spikes) at t=1 and t=2
    val sparseEvents = Seq(
      encodeEvent(0, 0), encodeEvent(0, 1), encodeEvent(0, 7), encodeEvent(0, 15),
      encodeEvent(3, 2), encodeEvent(3, 8), encodeEvent(3, 13)
    )
    val expZeroImg = refForward(cfg3, zeroPixels, ds1.weights, cfg3.snnThresholds)
    val expSparseAer = refForwardEvents(cfg3, sparseEvents, ds1.weights, cfg3.snnThresholds)
    val expEmptyAer = refForwardEvents(cfg3, Seq.empty, ds1.weights, cfg3.snnThresholds)
    assert(expZeroImg.activity == 0L && expEmptyAer.activity == 0L)
    assert(expSparseAer.inSpikes == sparseEvents.length.toLong && expSparseAer.activity > 0)

    test(new SnnCore(cfg3, enableWeightWrite = true)) { c =>
      c.clock.setTimeout(0)
      loadWeights(c, cfg3, ds1.weights)

      // 1) All-zero pixels (every layer sees 0 spikes on every step -> sLeak -> sFire skip)
      loadPixels(c, zeroPixels)
      val hwZero = runInference(c, useEvents = false)
      assert(hwZero.traces == expZeroImg.traces)
      assert(hwZero.outCounts == expZeroImg.outCounts)
      assert(hwZero.predClass == expZeroImg.predClass)
      assert(hwZero.activity == 0L)

      // 2) AER with active t=0, empty t=1 & t=2 (membrane leak across partial final groups), active t=3
      loadEvents(c, sparseEvents)
      val hwSparse = runInference(c, useEvents = true)
      assert(hwSparse.traces == expSparseAer.traces)
      assert(hwSparse.outCounts == expSparseAer.outCounts)
      assert(hwSparse.predClass == expSparseAer.predClass)
      assert(hwSparse.activity == expSparseAer.activity)
      assert(hwSparse.inSpikes == expSparseAer.inSpikes)
      assert(hwSparse.layerSpikes == expSparseAer.layerSpikes)

      // 3) Empty AER stream (0 events across all timesteps)
      val hwEmpty = runInference(c, useEvents = true)
      assert(hwEmpty.traces == expEmptyAer.traces)
      assert(hwEmpty.activity == 0L)
      assert(hwEmpty.inSpikes == 0L)
    }
  }

  it should "reject partial multi-PE bank exports in Top.resolveWeightFiles and elaborate Top for basys3 and pynqz2" in {
    val cfgPe2 = NetConfig.tiny.copy(numPe = 2)
    val tmpDir = Files.createTempDirectory("snn_pe2_resolve")
    try {
      // Only b0 files present (b1 missing) -> must throw IllegalArgumentException
      Files.write(tmpDir.resolve("snn_l1_b0.hex"), "00\n".getBytes(StandardCharsets.UTF_8))
      Files.write(tmpDir.resolve("snn_l2_b0.hex"), "00\n".getBytes(StandardCharsets.UTF_8))
      assertThrows[IllegalArgumentException] {
        Top.resolveWeightFiles("snn", cfgPe2, tmpDir.toFile)
      }

      // Add l1_b1, still missing l2_b1 -> must throw IllegalArgumentException
      Files.write(tmpDir.resolve("snn_l1_b1.hex"), "00\n".getBytes(StandardCharsets.UTF_8))
      assertThrows[IllegalArgumentException] {
        Top.resolveWeightFiles("snn", cfgPe2, tmpDir.toFile)
      }

      // Add l2_b1 -> all 4 banked files resolve cleanly
      Files.write(tmpDir.resolve("snn_l2_b1.hex"), "00\n".getBytes(StandardCharsets.UTF_8))
      val resolved = Top.resolveWeightFiles("snn", cfgPe2, tmpDir.toFile)
      assert(resolved.length == 2)
      assert(resolved(0).length == 2 && resolved(1).length == 2)
      assert(resolved(0)(0).exists(_.endsWith("/snn_l1_b0.hex")))
      assert(resolved(0)(1).exists(_.endsWith("/snn_l1_b1.hex")))
      assert(resolved(1)(0).exists(_.endsWith("/snn_l2_b0.hex")))
      assert(resolved(1)(1).exists(_.endsWith("/snn_l2_b1.hex")))
    } finally {
      deleteTempDir(tmpDir)
    }

    // Verify Top elaborates cleanly to SystemVerilog for both Basys 3 and PYNQ-Z2 with num_pe = 2 SnnCore
    for (board <- Seq(Board.basys3, Board.pynqz2)) {
      val sv = ChiselStage.emitSystemVerilog(
        new Top(board, _ => new SnnCore(cfgPe2), cfgPe2.nIn),
        firtoolOpts = Array("-disable-all-randomization", "-strip-debug-info")
      )
      assert(sv.contains("module Top("), s"${board.name}: missing Top module")
      assert(sv.contains("weightBanks_0") && sv.contains("weightBanks_1"), s"${board.name}: missing num_pe=2 banks")
    }
  }

  it should "verify the real exported 784-128-10 model weights and thresholds bit-for-bit" in {
    val cfg = NetConfig.load("../config/network.json")
    assert(cfg.layers == Seq(784, 128, 10))
    assert(cfg.timesteps == 25)
    assert(cfg.leakShift == 3)
    assert(cfg.resetSubtract)
    assert(cfg.lfsrSeed == 0xACE1)
    assert(cfg.snnThresholds == Seq(355, 398))
    assert(cfg.inputSize.contains(28))
    assert(!cfg.bias)
    assert(cfg.encoding == "rate_lfsr")

    val weightFiles = Top.resolveWeightFiles("snn", cfg, new File("../weights"))
    assert(weightFiles.length == 2)
    assert(weightFiles(0).length == cfg.effPe(0))
    assert(weightFiles(1).length == cfg.effPe(1))
    assert(weightFiles(0)(0).exists(_.endsWith("/snn_l1_b0.hex")))
    assert(weightFiles(1)(0).exists(_.endsWith("/snn_l2_b0.hex")))

    val weights = readBankedHex(cfg, weightFiles)

    // Deterministic synthetic 28x28 digit-like ("7") pattern with realistic MNIST-like sparsity (~14% non-zero)
    val syntheticPixels: Seq[Int] = (0 until 784).map { idx =>
      val r = idx / 28
      val col = idx % 28
      val topBar = (r >= 5 && r <= 7) && (col >= 7 && col <= 20)
      val diag = (r >= 8 && r <= 22) && math.abs(col - (20 - (r - 8) * 10 / 14)) <= 1
      if (topBar || diag) 220 else 0
    }
    // 1) Full unmodified config/network.json (T = 25): sparse AER stream across t = 0..24
    //    plus optional full MNIST golden vectors when sw/data/vectors/snn_mnist.json exists.
    val aerEvents: Seq[Int] = (0 until cfg.timesteps by 2).flatMap { t =>
      val r = 6 + (t % 15)
      val col = 10 + (t % 9)
      Seq(encodeEvent(t, r * 28 + col), encodeEvent(t, r * 28 + col + 1))
    }
    val expAer = refForwardEvents(cfg, aerEvents, weights, cfg.snnThresholds)
    assert(expAer.inSpikes == aerEvents.length.toLong && expAer.activity > 0)

    val mnistVecFile = new File("../sw/data/vectors/snn_mnist.json")
    val mnistOpt = if (mnistVecFile.isFile) {
      val src = Source.fromFile(mnistVecFile, "UTF-8")
      val j = try ujson.read(src.mkString) finally src.close()
      Some(parseGoldenJson(j, numPe = cfg.numPe))
    } else None

    val tAer0 = System.nanoTime()
    test(new SnnCore(cfg, weightInitFiles = weightFiles, enableWeightWrite = false)) { c =>
      c.clock.setTimeout(0)

      loadEvents(c, aerEvents)
      val hwAer = runInference(c, useEvents = true, maxCycles = 5000000)
      assert(hwAer.traces.length == cfg.timesteps * (128 + 10))
      assert(hwAer.traces == expAer.traces, "784-128-10 AER trace mismatch")
      assert(hwAer.outCounts == expAer.outCounts, "784-128-10 AER outCounts mismatch")
      assert(hwAer.predClass == expAer.predClass, "784-128-10 AER pred mismatch")
      assert(hwAer.activity == expAer.activity, "784-128-10 AER activity mismatch")
      assert(hwAer.inSpikes == expAer.inSpikes)
      assert(hwAer.layerSpikes == expAer.layerSpikes)

      mnistOpt.foreach { mnistDs =>
        assert(mnistDs.cfg.layers == cfg.layers)
        assert(mnistDs.cfg.timesteps == cfg.timesteps)
        assert(mnistDs.cfg.snnThresholds == cfg.snnThresholds)
        for ((sample, idx) <- mnistDs.samples.take(1).zipWithIndex) {
          loadPixels(c, sample.inputUint8)
          val hw = runInference(c, useEvents = false, maxCycles = 5000000)
          assertMatchesGolden(s"mnist-img[$idx]", cfg, sample, hw)
        }
      }

      val aerMs = (System.nanoTime() - tAer0) / 1000000L
      info(
        s"Real 784-128-10 AER (T=${cfg.timesteps}): pred=${hwAer.predClass} " +
          s"cycles=${hwAer.cycles} activity=${hwAer.activity} wall-time=${aerMs} ms"
      )
    }

    // 2) Deterministic non-trivial 784-pixel LFSR image on the exact real .hex weights & thresholds [355, 398].
    //    Uses T=2 in CI so Treadle (~765 cyc/s) stays fast (~25 s) while exercising full LFSR encoding,
    //    multi-step membrane leak/persistence, and firing in both hidden and output layers.
    val imgCfg = cfg.copy(timesteps = 2)
    val expImg = refForward(imgCfg, syntheticPixels, weights, imgCfg.snnThresholds)
    assert(expImg.inSpikes > 0 && expImg.layerSpikes.head > 0 && expImg.layerSpikes(1) > 0 && expImg.activity > 0)

    val tImg0 = System.nanoTime()
    test(new SnnCore(imgCfg, weightInitFiles = weightFiles, enableWeightWrite = false)) { c =>
      c.clock.setTimeout(0)

      loadPixels(c, syntheticPixels)
      val hwImg = runInference(c, useEvents = false, maxCycles = 5000000)
      assert(hwImg.traces.length == imgCfg.timesteps * (128 + 10))
      assert(hwImg.traces == expImg.traces, "784-128-10 image trace mismatch")
      assert(hwImg.outCounts == expImg.outCounts, "784-128-10 image outCounts mismatch")
      assert(hwImg.predClass == expImg.predClass, "784-128-10 image pred mismatch")
      assert(hwImg.activity == expImg.activity, "784-128-10 image activity mismatch")
      assert(hwImg.inSpikes == expImg.inSpikes)
      assert(hwImg.layerSpikes == expImg.layerSpikes)

      val imgMs = (System.nanoTime() - tImg0) / 1000000L
      info(
        s"Real 784-128-10 LFSR img (T=${imgCfg.timesteps}): pred=${hwImg.predClass} " +
          s"counts=${hwImg.outCounts.mkString("[", ",", "]")} cycles=${hwImg.cycles} " +
          s"activity=${hwImg.activity} wall-time=${imgMs} ms"
      )
    }
  }

  "NetConfig validation" should "reject invalid reset, encoding, bias, input_size, and num_pe values" in {
    // Constructor validation
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(numPe = 0) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(numPe = -2) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(weightBits = 1) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(activationBits = 0) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(leakShift = -1) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(layers = Seq(16, 1), snnThresholds = Seq.empty) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(layers = Seq(1, 8, 4)) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(bias = true) }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(encoding = "latency") }
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(inputSize = Some(5)) } // 5*5 != 16
    assertThrows[IllegalArgumentException] { NetConfig.tiny.copy(inputSize = Some(0)) }
    assert(NetConfig.tiny.copy(inputSize = Some(4)).inputSize.contains(4))

    // parseReset strictness
    assert(NetConfig.parseReset("subtract"))
    assert(!NetConfig.parseReset("zero"))
    assertThrows[IllegalArgumentException] { NetConfig.parseReset("hard") }
    assertThrows[IllegalArgumentException] { NetConfig.parseReset("SUBTRACT") }
    assertThrows[IllegalArgumentException] { NetConfig.parseReset("") }

    // JSON file loading validation
    val tmpDir = Files.createTempDirectory("snn_cfg_validate")
    try {
      def writeAndLoad(name: String, json: String): NetConfig = {
        val p = tmpDir.resolve(name)
        Files.write(p, json.getBytes(StandardCharsets.UTF_8))
        NetConfig.load(p.toString)
      }

      assertThrows[IllegalArgumentException] {
        writeAndLoad(
          "bad_reset.json",
          """{"common":{"layers":[16,8,4],"input_size":4,"weight_bits":8,"activation_bits":8,"bias":false,"num_pe":1},
            |"snn":{"timesteps":4,"leak_shift":3,"reset":"clamp","encoding":"rate_lfsr","lfsr_seed":44257}}""".stripMargin
        )
      }
      assertThrows[IllegalArgumentException] {
        writeAndLoad(
          "bad_encoding.json",
          """{"common":{"layers":[16,8,4],"input_size":4,"weight_bits":8,"activation_bits":8,"bias":false,"num_pe":1},
            |"snn":{"timesteps":4,"leak_shift":3,"reset":"subtract","encoding":"poisson","lfsr_seed":44257}}""".stripMargin
        )
      }
      assertThrows[IllegalArgumentException] {
        writeAndLoad(
          "bad_bias.json",
          """{"common":{"layers":[16,8,4],"input_size":4,"weight_bits":8,"activation_bits":8,"bias":true,"num_pe":1},
            |"snn":{"timesteps":4,"leak_shift":3,"reset":"subtract","encoding":"rate_lfsr","lfsr_seed":44257}}""".stripMargin
        )
      }
      assertThrows[IllegalArgumentException] {
        writeAndLoad(
          "bad_input_size.json",
          """{"common":{"layers":[16,8,4],"input_size":28,"weight_bits":8,"activation_bits":8,"bias":false,"num_pe":1},
            |"snn":{"timesteps":4,"leak_shift":3,"reset":"subtract","encoding":"rate_lfsr","lfsr_seed":44257}}""".stripMargin
        )
      }
      assertThrows[IllegalArgumentException] {
        writeAndLoad(
          "bad_num_pe.json",
          """{"common":{"layers":[16,8,4],"input_size":4,"weight_bits":8,"activation_bits":8,"bias":false,"num_pe":0},
            |"snn":{"timesteps":4,"leak_shift":3,"reset":"subtract","encoding":"rate_lfsr","lfsr_seed":44257}}""".stripMargin
        )
      }
    } finally {
      deleteTempDir(tmpDir)
    }
  }
}
