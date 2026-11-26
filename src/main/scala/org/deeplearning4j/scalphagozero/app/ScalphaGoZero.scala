package org.deeplearning4j.scalphagozero.app

import org.deeplearning4j.scalphagozero.benchmark.BenchmarkRunner

/**
  * Entry point:
  *  - no args      → interactive Demo
  *  - gtp          → GTP client for Sabaki / GUIs
  *  - benchmark …  → non-interactive baseline harness
  *
  * @author Max Pumperla
  * @author Barry Becker
  */
object ScalphaGoZero extends App {

  println("args = " + args.mkString(", "))
  if (args.isEmpty) {
    new Demo().run()
  } else
    args(0) match {
      case "gtp" =>
        new GtpClient().run()
      case "benchmark" =>
        val config = BenchmarkRunner.parseArgs(args.drop(1))
        new BenchmarkRunner(config).run()
      case other =>
        System.err.println(s"Unknown mode '$other'. Use no args (demo), 'gtp', or 'benchmark'.")
        sys.exit(1)
    }
}
