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

  private def configureJavaCpp(preloadCuda: Boolean): Unit = {
    setDefaultProperty("org.bytedeco.javacpp.nopointergc", "true")
    setDefaultProperty("org.bytedeco.javacpp.maxbytes", "2G")
    setDefaultProperty("org.bytedeco.javacpp.maxphysicalbytes", "6G")
    // Fat-jar assembly may drop Log4j plugin metadata; silence StatusLogger when using Logback.
    setDefaultProperty("log4j2.statusLoggerLevel", "OFF")
    // Eval compares frozen weights and must not call cudaSetDevice. Doing that before
    // the state dict is applied crashes this JDK inside the C2 compiler.
    if (preloadCuda) CudaBootstrap.preload()
  }

  private val interpreterModes: Set[String] = Set("eval", "generate", "train")

  /**
    * Temurin 21.0.10 access-violates in jvm.dll while compiling the checkpoint load.
    * Restart eval, generate, and train in the interpreter before any LibTorch class initializes.
    * The GPU matmul still runs; only the Java compiler is off.
    */
  private def restartEvalInInterpreter(argv: Array[String]): Unit = {
    if (!argv.headOption.exists(interpreterModes.contains)) return
    if (!System.getProperty("java.version", "").startsWith("21.")) return
    val vmArgs = java.lang.management.ManagementFactory.getRuntimeMXBean.getInputArguments
    if (vmArgs.contains("-Xint")) {
      println("runtime=interpreter")
      return
    }
    val exeName = if (System.getProperty("os.name", "").toLowerCase.contains("win")) "java.exe" else "java"
    val javaBin = java.nio.file.Path.of(System.getProperty("java.home"), "bin", exeName).toString
    val cmd = new java.util.ArrayList[String]()
    cmd.add(javaBin)
    val vmIt = vmArgs.iterator()
    while (vmIt.hasNext) {
      val _ = cmd.add(vmIt.next())
    }
    cmd.add("-Xint")
    cmd.add("-cp")
    cmd.add(System.getProperty("java.class.path"))
    cmd.add("org.deeplearning4j.scalphagozero.app.ScalphaGoZero")
    argv.foreach(cmd.add)
    val child = new ProcessBuilder(cmd).inheritIO().start()
    sys.exit(child.waitFor())
  }

  def main(args: Array[String]): Unit = {
    val argv = Option(args).getOrElse(Array.empty[String])
    restartEvalInInterpreter(argv)
    configureJavaCpp(preloadCuda = !argv.headOption.contains("eval"))
    // Never print to stdout in gtp mode — Sabaki parses stdout as GTP and warning-icons any junk.
    val javaDesc = s"java=${System.getProperty("java.version")} ${System.getProperty("java.vm.name")}"
    if (argv.headOption.contains("gtp")) {
      System.err.println("args = " + argv.mkString(", "))
      System.err.println(javaDesc)
    } else {
      println("args = " + argv.mkString(", "))
      println(javaDesc)
    }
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
        case "generate" =>
          GenerationRunner.run(argv.drop(1))
        case other =>
          System.err.println(s"Unknown mode '$other'. Use no args (demo), 'gtp', 'benchmark', 'train', 'eval', or 'generate'.")
          sys.exit(1)
      }
  }
}
