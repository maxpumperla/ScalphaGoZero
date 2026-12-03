package org.deeplearning4j.scalphagozero.app

import org.deeplearning4j.scalphagozero.benchmark.BenchmarkRunner
import org.deeplearning4j.scalphagozero.ml.storch.CudaBootstrap

/**
  * Entry point:
  *  - no args      → interactive Demo
  *  - gtp          → GTP client for Sabaki / GUIs
  *  - benchmark …  → non-interactive baseline harness
  *  - train …      → one self-play chunk with checkpoint save (overnight scripts)
  *  - eval …       → frozen challenger vs opponent win-rate (StrengthProxy)
  *
  * @author Max Pumperla
  * @author Barry Becker
  */
object ScalphaGoZero {

  /** Must run before any JavaCPP/LibTorch class loads (DeallocatorThread is decided at Pointer clinit). */
  private def setDefaultProperty(key: String, value: String): Unit =
    if (System.getProperty(key) == null) {
      System.setProperty(key, value)
      ()
    }

  private def configureJavaCpp(): Unit = {
    setDefaultProperty("org.bytedeco.javacpp.nopointergc", "true")
    setDefaultProperty("org.bytedeco.javacpp.maxbytes", "2G")
    setDefaultProperty("org.bytedeco.javacpp.maxphysicalbytes", "6G")
    // Fat-jar assembly may drop Log4j plugin metadata; silence StatusLogger when using Logback.
    setDefaultProperty("log4j2.statusLoggerLevel", "OFF")
    CudaBootstrap.preload()
  }

  def main(args: Array[String]): Unit = {
    configureJavaCpp()
    val argv = Option(args).getOrElse(Array.empty[String])
    // Never print to stdout in gtp mode — Sabaki parses stdout as GTP and warning-icons any junk.
    if (argv.headOption.contains("gtp")) System.err.println("args = " + argv.mkString(", "))
    else println("args = " + argv.mkString(", "))
    if (argv.isEmpty) {
      new Demo().run()
    } else
      argv(0) match {
        case "gtp" =>
          GtpClient.run(argv.drop(1))
        case "benchmark" =>
          val config = BenchmarkRunner.parseArgs(argv.drop(1))
          val _ = new BenchmarkRunner(config).run()
        case "train" =>
          TrainRunner.run(argv.drop(1))
        case "eval" =>
          EvalRunner.run(argv.drop(1))
        case other =>
          System.err.println(s"Unknown mode '$other'. Use no args (demo), 'gtp', 'benchmark', 'train', or 'eval'.")
          sys.exit(1)
      }
  }
}
