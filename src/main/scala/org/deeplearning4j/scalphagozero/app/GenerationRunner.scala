package org.deeplearning4j.scalphagozero.app

import java.nio.file.{Files, Path, StandardCopyOption}

import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.app.config.GenerationConfigParser
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.experience.{ExperienceTargets, ZeroExperienceBuffer}
import org.deeplearning4j.scalphagozero.ml.{BatchSlicer, InferenceService, MlBackend}
import org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel

import scala.util.Random

object GenerationRunner {

  def run(args: Array[String]): Unit = {
    val config = GenerationConfigParser.parse(args)
    val parent = Path.of(config.parentPath)
    val candidate = Path.of(config.candidatePath)
    if (!Files.exists(parent)) {
      System.err.println(s"Parent model not found: $parent")
      Runtime.getRuntime.halt(1)
    }
    val backend = MlBackend.fromEnvOrDefault
    if (backend != MlBackend.Storch) {
      System.err.println("generate requires the Storch backend")
      Runtime.getRuntime.halt(1)
    }
    val encoder = ZeroEncoder(config.boardSize)
    val model = StorchPolicyValueModel
      .load(parent, None, config.learningRate)
      .asInstanceOf[StorchPolicyValueModel]
    println(
      s"=== ScalphaGoZero generate parent=$parent candidate=$candidate " +
        s"games=${config.games} rounds=${config.roundsPerMove} steps=${config.steps} " +
        s"minibatch=${config.minibatch} lr=${config.learningRate} ==="
    )
    System.out.flush()

    val service =
      if (config.evalBatchSize > 1 || config.parallelGames > 1)
        Some(new InferenceService(model, config.evalBatchSize, config.parallelGames))
      else None

    val collectors = Trainer(batchSize = config.games).collectEpisodes(
      episodes = config.games,
      makeAgents = { i =>
        val black = ZeroAgent.forSelfPlay(
          model, encoder, config.roundsPerMove,
          rand = new Random(config.seed + 2L * i),
          evalBatchSize = config.evalBatchSize,
          inference = service
        )
        val white = ZeroAgent.forSelfPlay(
          model, encoder, config.roundsPerMove,
          rand = new Random(config.seed + 2L * i + 1),
          evalBatchSize = config.evalBatchSize,
          inference = service
        )
        (black, white)
      },
      parallelGames = config.parallelGames,
      inference = service,
      progress = true
    )
    val experience = ZeroExperienceBuffer.combineExperience(
      collectors,
      stateCHWShape = Array(encoder.numPlanes, encoder.boardSize, encoder.boardSize)
    )
    val batch = ExperienceTargets.toBatch(experience)
    val rng = new Random(config.seed)
    val n = batch.stateShape(0)
    var first = Double.NaN
    var last = Double.NaN
    var step = 0
    while (step < config.steps) {
      val take = math.min(config.minibatch, n)
      val offset = if (n <= take) 0 else rng.nextInt(n - take + 1)
      val loss = model.fitLoss(BatchSlicer.slice(batch, offset, take))
      if (step == 0) first = loss
      last = loss
      println(f"step ${step + 1}/${config.steps} loss=$loss%.6f examples=$n")
      System.out.flush()
      step += 1
    }
    println(f"loss first=$first%.6f last=$last%.6f")
    if (!GenerationGate.lossDropped(first, last)) {
      println("generate result=loss-flat")
      System.out.flush()
      Runtime.getRuntime.halt(2)
    }
    val parentDir = candidate.getParent
    if (parentDir != null) {
      val _ = Files.createDirectories(parentDir)
    }
    val tmp = Path.of(candidate.toString + ".tmp")
    model.save(tmp)
    val _ = Files.move(tmp, candidate, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    println(s"candidate saved: $candidate")
    println("generate result=loss-dropped")
    System.out.flush()
    Runtime.getRuntime.halt(0)
  }
}