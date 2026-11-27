package org.deeplearning4j.scalphagozero.app

import java.nio.file.{Files, Path, StandardCopyOption}

import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{MlBackend, PolicyValueModel, PolicyValueModels}

import scala.util.Random

/**
  * Non-interactive self-play training chunk: load (or seed) a checkpoint, train for N episodes,
  * atomically save back to `--model`. Designed for overnight scripts that restart the JVM each chunk.
  *
  * Saves after every training batch (not only at the end) so a mid-chunk SIGKILL still keeps
  * earlier progress on disk.
  */
object TrainRunner {

  final case class Config(
      boardSize: Int = 9,
      blocks: Int = 3,
      roundsPerMove: Int = 50,
      episodes: Int = 10,
      batchSize: Int = 5,
      modelPath: String = "models/model_size_9_layers_3_trained.storch",
      seedModelPath: String = "models/model_size_9_layers_3.storch",
      seed: Long = 1L
  )

  def run(args: Array[String]): Unit = {
    val config = parseArgs(args)
    val backend = MlBackend.fromEnvOrDefault
    val encoder = ZeroEncoder(config.boardSize)
    val modelPath = Path.of(config.modelPath)

    val model = loadOrSeed(backend, encoder, config)
    println(
      s"=== ScalphaGoZero train board=${config.boardSize} blocks=${config.blocks} " +
        s"rounds=${config.roundsPerMove} episodes=${config.episodes} batch=${config.batchSize} ==="
    )
    println(s"model=${config.modelPath}")
    System.out.flush()

    val rnd = new Random(config.seed)
    val blackAgent = ZeroAgent.forSelfPlay(model, encoder, config.roundsPerMove, rand = rnd)
    val whiteAgent =
      ZeroAgent.forSelfPlay(model, encoder, config.roundsPerMove, rand = new Random(config.seed + 1))

    val started = System.currentTimeMillis()
    val stats = Trainer(config.batchSize).runSimulationsAndTrain(
      config.episodes,
      blackAgent,
      whiteAgent,
      verbose = false,
      progress = true,
      afterBatch = { episode =>
        atomicSave(model, modelPath)
        println(s"checkpoint saved after episode $episode -> $modelPath")
        System.out.flush()
      }
    )
    val wallSec = (System.currentTimeMillis() - started) / 1000.0

    println(
      f"train chunk done: episodes=${stats.numEpisodes} wall=${wallSec}%.1fs " +
        f"sec/episode=${stats.secondsPerEpisode}%.2f saved=$modelPath"
    )
    System.out.flush()
    // Sentinel for the overnight shell (survives native teardown crashes / missing ripgrep).
    try {
      val ok = Path.of("logs/last-train-chunk.ok")
      val parent = ok.getParent
      if (parent != null) {
        val _ = Files.createDirectories(parent)
      }
      Files.writeString(ok, s"${System.currentTimeMillis()} $modelPath\n")
    } catch {
      case _: Throwable => ()
    }
    // LibTorch/JavaCPP often SIGSEGVs in native teardown after a successful chunk.
    // Halt skips shutdown hooks so the overnight script sees a clean exit 0.
    Runtime.getRuntime.halt(0)
  }

  private def loadOrSeed(backend: MlBackend, encoder: ZeroEncoder, config: Config): PolicyValueModel = {
    val modelPath = Path.of(config.modelPath)
    val seedPath = Path.of(config.seedModelPath)
    if (Files.exists(modelPath)) {
      println(s"Loading training model from $modelPath")
      PolicyValueModels.load(backend, modelPath)
    } else if (Files.exists(seedPath)) {
      println(s"Training model missing; seeding from $seedPath")
      PolicyValueModels.load(backend, seedPath)
    } else {
      println(s"No checkpoint at $modelPath or $seedPath; creating fresh Dual-ResNet")
      PolicyValueModels.create(backend, config.blocks, encoder.numPlanes, encoder.boardSize)
    }
  }

  /** Write via `.tmp` then replace so a kill mid-save does not corrupt the last good file. */
  private[app] def atomicSave(model: PolicyValueModel, modelPath: Path): Unit = {
    val parent = modelPath.getParent
    if (parent != null) {
      val _ = Files.createDirectories(parent)
    }
    val tmp = Path.of(modelPath.toString + ".tmp")
    model.save(tmp)
    val _ = Files.move(tmp, modelPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
  }

  def parseArgs(args: Array[String]): Config = {
    var config = Config()
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--board-size" =>
          require(i + 1 < args.length, "--board-size requires a value")
          config = config.copy(boardSize = args(i + 1).toInt); i += 2
        case "--blocks" =>
          require(i + 1 < args.length, "--blocks requires a value")
          config = config.copy(blocks = args(i + 1).toInt); i += 2
        case "--rounds" =>
          require(i + 1 < args.length, "--rounds requires a value")
          config = config.copy(roundsPerMove = args(i + 1).toInt); i += 2
        case "--episodes" =>
          require(i + 1 < args.length, "--episodes requires a value")
          config = config.copy(episodes = args(i + 1).toInt); i += 2
        case "--batch" =>
          require(i + 1 < args.length, "--batch requires a value")
          config = config.copy(batchSize = args(i + 1).toInt); i += 2
        case "--model" =>
          require(i + 1 < args.length, "--model requires a path")
          config = config.copy(modelPath = args(i + 1)); i += 2
        case "--seed-model" =>
          require(i + 1 < args.length, "--seed-model requires a path")
          config = config.copy(seedModelPath = args(i + 1)); i += 2
        case "--seed" =>
          require(i + 1 < args.length, "--seed requires a value")
          config = config.copy(seed = args(i + 1).toLong); i += 2
        case other =>
          throw new IllegalArgumentException(s"Unknown train argument: $other")
      }
    }
    config
  }
}
