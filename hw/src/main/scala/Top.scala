package top

import chisel3._
import chisel3.util._
import _root_.circt.stage.ChiselStage
import common._

case class Board(name: String, clockHz: Int, baud: Int = 115200)

object Board {
  val basys3 = Board("basys3", 100000000)
  val pynqz2 = Board("pynqz2", 125000000)

  def byName(name: String): Board = name match {
    case "basys3" => basys3
    case "pynqz2" => pynqz2
    case other    => throw new IllegalArgumentException(s"unknown board '$other' (basys3 | pynqz2)")
  }
}

/** FPGA top level. Port names match fpga/constraints/<board>.xdc. */
class Top(board: Board, mkAccel: Int => Accelerator, nIn: Int) extends RawModule {
  val clk = IO(Input(Clock()))
  val rstBtn = IO(Input(Bool()))
  val uartRx = IO(Input(Bool()))
  val uartTx = IO(Output(Bool()))
  val led = IO(Output(UInt(4.W)))

  // Synchronize the (active-high) reset button into the clock domain.
  val rstSync = withClockAndReset(clk, false.B) {
    RegNext(RegNext(rstBtn, true.B), true.B)
  }

  withClockAndReset(clk, rstSync) {
    val rx = Module(new UartRx(board.clockHz, board.baud))
    val tx = Module(new UartTx(board.clockHz, board.baud))
    val proto = Module(new HostProtocol(nIn))
    val accel = Module(mkAccel(nIn))

    rx.io.rxd := uartRx
    uartTx := tx.io.txd
    proto.io.rx := rx.io.out
    tx.io.in <> proto.io.tx
    accel.io <> proto.io.accel

    // LED3: ~1 Hz heartbeat, LED2: busy, LED1..0: last result (low bits)
    val beat = RegInit(0.U(27.W))
    beat := beat + 1.U
    led := Cat(beat(26), accel.io.busy, proto.io.lastResult(1, 0))
  }
}

object Top {

  /** Locate exported weights/<net>_l<layer>_b<bank>.hex files (docs/spec.md) for every active bank.
    * Uses canonical forward-slash paths so Vivado resolves $readmemh regardless of CWD.
    * Layer l resolves effPe = cfg.numPe min cfg.fanOut(l) banks.
    */
  def resolveWeightFiles(
      net: String,
      cfg: NetConfig,
      weightsDir: java.io.File = new java.io.File(sys.env.getOrElse("WEIGHTS_DIR", "../weights"))
  ): Seq[Seq[Option[String]]] = {
    val expectedPerLayer = (0 until cfg.numLayers).map { l =>
      (0 until cfg.effPe(l)).map { b =>
        new java.io.File(weightsDir, s"${net}_l${l + 1}_b${b}.hex")
      }
    }
    val allExpected = expectedPerLayer.flatten
    val present = allExpected.filter(_.isFile)
    if (present.length == allExpected.length) {
      expectedPerLayer.map(_.map(f => Some(f.getCanonicalPath.replace('\\', '/'))))
    } else if (present.nonEmpty) {
      val missing = allExpected.filterNot(_.isFile).map(_.getPath).mkString(", ")
      throw new IllegalArgumentException(s"incomplete weight export for '$net'; missing: $missing")
    } else {
      System.err.println(
        s"[warn] No weight .hex files found in ${weightsDir.getPath} for '$net' " +
          s"(expected ${allExpected.map(_.getName).mkString(", ")}). " +
          "WeightMem will be uninitialized (pruned to 0 by firtool) until weights are exported " +
          "or WEIGHTS_DIR is set."
      )
      expectedPerLayer.map(files => Seq.fill(files.length)(None))
    }
  }
}

/** sbt "runMain top.GenTop <board> <accel>", e.g. runMain top.GenTop basys3 dummy */
object GenTop extends App {
  val boardName = args.lift(0).getOrElse("basys3")
  val accelName = args.lift(1).getOrElse("dummy")
  val board = Board.byName(boardName)
  val cfg = NetConfig.load()

  val mkAccel: Int => Accelerator = accelName match {
    case "dummy" => n => new DummyAccel(n)
    case "snn" =>
      val weightFiles = Top.resolveWeightFiles("snn", cfg)
      if (cfg.snnThresholds.isEmpty) {
        System.err.println(
          "[warn] config/network.json has no export.snn.threshold entries; " +
            "falling back to default threshold 128 per layer."
        )
      }
      _ => new snn.SnnCore(cfg, weightInitFiles = weightFiles)
    case other => throw new IllegalArgumentException(s"accelerator '$other' not implemented yet")
  }

  ChiselStage.emitSystemVerilogFile(
    new Top(board, mkAccel, cfg.nIn),
    args = Array("--target-dir", s"generated/$boardName"),
    firtoolOpts = Array("-disable-all-randomization", "-strip-debug-info")
  )
}