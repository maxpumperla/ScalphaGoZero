package org.deeplearning4j.scalphagozero.benchmark

import java.lang.management.ManagementFactory
import java.nio.file.Path

import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.app.Trainer
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ InferenceService, MlBackend, PolicyValueModel, PolicyValueModels }

import scala.sys.process._
import scala.util.Random

/**
  * Non-interactive benchmark: self-play training throughput + strength proxy vs a frozen model.
  */
class BenchmarkRunner(config: BenchmarkConfig) {

  private val backend: MlBackend = MlBackend.fromString(config.mlBackend)

  def run(): BenchmarkResult = {
    println(s"=== ScalphaGoZero benchmark config=${config.name} backend=$backend ===")
    println(
      s"board=${config.boardSize} blocks=${config.residualBlocks} rounds=${config.roundsPerMove} " +
        s"episodes=${config.episodes} batch=${config.batchSize} evalBatch=${config.evalBatchSize} " +
        s"parallelGames=${config.parallelGames} evalGames=${config.evalGames}"
    )

    val encoder = ZeroEncoder(config.boardSize)
    val trainModel = createOrLoadModel(config.residualBlocks, encoder, config.loadPretrained, None)
    val opponentModel = loadFrozenOpponent(encoder)

    val service =
      if (config.evalBatchSize > 1 || config.parallelGames > 1)
        Some(new InferenceService(trainModel, config.evalBatchSize, config.parallelGames))
      else None
    val trainer = Trainer(config.batchSize)
    val trainStats = trainer.runSimulationsAndTrain(
      config.episodes,
      makeAgents = { i =>
        val black = ZeroAgent.forSelfPlay(
          trainModel,
          encoder,
          config.roundsPerMove,
          rand = new Random(config.seed + 2L * i),
          evalBatchSize = config.evalBatchSize,
          inference = service
        )
        val white = ZeroAgent.forSelfPlay(
          trainModel,
          encoder,
          config.roundsPerMove,
          rand = new Random(config.seed + 2L * i + 1),
          evalBatchSize = config.evalBatchSize,
          inference = service
        )
        (black, white)
      },
      parallelGames = config.parallelGames,
      inference = service,
      verbose = false
    )
    println(
      f"training done: sim=${trainStats.simulationTimeMs / 1000.0}%.1fs " +
        f"train=${trainStats.trainingTimeMs / 1000.0}%.1fs " +
        f"sec/episode=${trainStats.secondsPerEpisode}%.2f"
    )

    val strength =
      if (config.evalGames <= 0)
        StrengthProxyResult(0, 0, 0)
      else {
        println(s"=== strength proxy: ${config.evalGames} games vs ${config.pretrainedModelPath} ===")
        StrengthProxy.evaluate(
          challengerModel = trainModel,
          opponentModel = opponentModel,
          encoder = encoder,
          games = config.evalGames,
          roundsPerMove = config.evalRoundsPerMove,
          seed = config.seed + 1000
        )
      }

    val peakHeapMb = ManagementFactory.getMemoryMXBean.getHeapMemoryUsage.getUsed / (1024 * 1024)
    val result = BenchmarkResult(
      date = BenchmarkResult.today,
      configName = config.name,
      scalphaGoVersion = BenchmarkRunner.ProjectVersion,
      gitSha = BenchmarkRunner.gitSha,
      scalaVersion = BenchmarkRunner.ScalaVersion,
      nd4jVersion = BenchmarkRunner.StorchVersion,
      os = s"${System.getProperty("os.name")} ${System.getProperty("os.arch")}",
      cpu = Option(System.getenv("PROCESSOR_IDENTIFIER"))
        .orElse(Option(System.getProperty("os.arch")))
        .getOrElse("unknown"),
      gpu = "none/cpu",
      numCores = Runtime.getRuntime.availableProcessors(),
      maxHeapMb = Runtime.getRuntime.maxMemory() / (1024 * 1024),
      boardSize = config.boardSize,
      residualBlocks = config.residualBlocks,
      batchSize = config.batchSize,
      roundsPerMove = config.roundsPerMove,
      episodes = config.episodes,
      simulationSeconds = trainStats.simulationTimeMs / 1000.0,
      trainingSeconds = trainStats.trainingTimeMs / 1000.0,
      secondsPerEpisode = trainStats.secondsPerEpisode,
      secondsTrainingPerBatch = trainStats.secondsTrainingPerBatch,
      totalSeconds = trainStats.totalTimeMs / 1000.0,
      peakHeapMb = peakHeapMb,
      strengthGames = strength.games,
      challengerWins = strength.challengerWins,
      opponentWins = strength.opponentWins,
      strengthWinRate = strength.winRate,
      notes = s"phase10-finale-1.2.0;backend=$backend;quiet-selfplay",
      evalBatchSize = config.evalBatchSize,
      parallelGames = config.parallelGames,
      device = trainModel.deviceName
    )

    BenchmarkResult.appendCsv(result)
    println(s"Appended results to ${BenchmarkResult.CsvPath}")
    println(
      f"strength win rate=${result.strengthWinRate * 100}%.1f%% " +
        s"(${result.challengerWins}/${result.strengthGames})"
    )
    result
  }

  private def loadFrozenOpponent(encoder: ZeroEncoder): PolicyValueModel = {
    val path = Path.of(config.pretrainedModelPath)
    if (path.toFile.exists()) {
      println(s"Loading frozen opponent from $path")
      PolicyValueModels.load(backend, path)
    } else {
      println(s"WARNING: frozen model not found at $path; using a fresh model as opponent")
      PolicyValueModels.create(backend, config.residualBlocks, encoder.numPlanes, encoder.boardSize)
    }
  }

  private def createOrLoadModel(
      numLayers: Int,
      encoder: ZeroEncoder,
      loadPretrained: Boolean,
      pathOpt: Option[String]
  ): PolicyValueModel =
    if (loadPretrained) {
      val path = Path.of(pathOpt.getOrElse(config.pretrainedModelPath))
      println(s"Loading training model from $path")
      PolicyValueModels.load(backend, path)
    } else {
      PolicyValueModels.create(backend, numLayers, encoder.numPlanes, encoder.boardSize)
    }
}

object BenchmarkRunner {
  val ProjectVersion = "1.2.0"
  /** Must match `scalaVersion` in build.sbt (not util.Properties — that reports the 2.13 stdlib under Scala 3). */
  val ScalaVersion = "3.6.4"
  /** Must match `storchVersion` in build.sbt (Maven Central storch_core line). */
  val StorchVersion = "0.7.6-1.5.12"
  @deprecated("Use StorchVersion", "1.2.0")
  val Nd4jVersion = StorchVersion

  def gitSha: String =
    try {
      Process(Seq("git", "rev-parse", "--short", "HEAD")).!!.trim
    } catch {
      case _: Exception => "unknown"
    }

  /** Parse `benchmark [--config NAME] [overrides...]` from program args (excluding leading "benchmark"). */
  def parseArgs(args: Array[String]): BenchmarkConfig = {
    var config = BenchmarkConfig.Smoke
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--config" =>
          require(i + 1 < args.length, "--config requires a value (A|B|smoke)")
          config = BenchmarkConfig.byName(args(i + 1))
          i += 2
        case "--backend" =>
          require(i + 1 < args.length, "--backend requires dl4j|storch")
          config = config.copy(mlBackend = args(i + 1)); i += 2
        case "--board-size" =>
          config = config.copy(boardSize = args(i + 1).toInt); i += 2
        case "--blocks" =>
          config = config.copy(residualBlocks = args(i + 1).toInt); i += 2
        case "--rounds" =>
          config = config.copy(roundsPerMove = args(i + 1).toInt); i += 2
        case "--episodes" =>
          config = config.copy(episodes = args(i + 1).toInt); i += 2
        case "--batch" =>
          config = config.copy(batchSize = args(i + 1).toInt); i += 2
        case "--eval-batch" =>
          config = config.copy(evalBatchSize = args(i + 1).toInt); i += 2
        case "--parallel-games" =>
          config = config.copy(parallelGames = args(i + 1).toInt); i += 2
        case "--eval-games" =>
          config = config.copy(evalGames = args(i + 1).toInt); i += 2
        case "--eval-rounds" =>
          config = config.copy(evalRoundsPerMove = args(i + 1).toInt); i += 2
        case "--seed" =>
          config = config.copy(seed = args(i + 1).toLong); i += 2
        case "--model" =>
          config = config.copy(pretrainedModelPath = args(i + 1)); i += 2
        case "--load-pretrained" =>
          config = config.copy(loadPretrained = true); i += 1
        case other =>
          throw new IllegalArgumentException(s"Unknown benchmark argument: $other")
      }
    }
    sys.env.get("SCALPHAGO_ML_BACKEND").foreach { b =>
      if (config.mlBackend == "storch") config = config.copy(mlBackend = b)
    }
    config
  }
}
