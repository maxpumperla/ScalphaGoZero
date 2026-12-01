package org.deeplearning4j.scalphagozero.app

import java.nio.file.{Files, Path, StandardCopyOption}

import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.app.config.{TrainConfig, TrainConfigParser}
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ InferenceService, MlBackend, PolicyValueModel, PolicyValueModels }

import scala.util.Random

/**
  * Non-interactive self-play training chunk: load (or seed) a checkpoint, train for N episodes,
  * atomically save back to `--model`. Designed for overnight scripts that restart the JVM each chunk.
  *
  * Saves after every training batch (not only at the end) so a mid-chunk SIGKILL still keeps
  * earlier progress on disk.
  */
object TrainRunner {

  def run(args: Array[String]): Unit = {
    val config = TrainConfigParser.parse(args)
    val backend = MlBackend.fromEnvOrDefault
    val encoder = ZeroEncoder(config.boardSize)
    val modelPath = Path.of(config.modelPath)

    val model = loadOrSeed(backend, encoder, config)
    println(
      s"=== ScalphaGoZero train board=${config.boardSize} blocks=${config.blocks} " +
        s"rounds=${config.roundsPerMove} episodes=${config.episodes} batch=${config.batchSize} " +
        s"evalBatch=${config.evalBatchSize} parallelGames=${config.parallelGames} ==="
    )
    println(s"model=${config.modelPath}")
    System.out.flush()

    val service =
      if (config.evalBatchSize > 1 || config.parallelGames > 1)
        Some(new InferenceService(model, config.evalBatchSize, config.parallelGames))
      else None

    val started = System.currentTimeMillis()
    val stats = Trainer(config.batchSize).runSimulationsAndTrain(
      config.episodes,
      makeAgents = { i =>
        val black = ZeroAgent.forSelfPlay(
          model,
          encoder,
          config.roundsPerMove,
          rand = new Random(config.seed + 2L * i),
          evalBatchSize = config.evalBatchSize,
          inference = service
        )
        val white = ZeroAgent.forSelfPlay(
          model,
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

  private def loadOrSeed(backend: MlBackend, encoder: ZeroEncoder, config: TrainConfig): PolicyValueModel = {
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
}
