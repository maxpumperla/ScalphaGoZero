package org.deeplearning4j.scalphagozero.app

import java.nio.file.{Files, Path}

import org.deeplearning4j.scalphagozero.app.config.EvalConfigParser
import org.deeplearning4j.scalphagozero.benchmark.StrengthProxy
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ ComputeDevice, MlBackend }
import org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel

/**
  * Non-interactive frozen-model strength eval: challenger vs opponent via [[StrengthProxy]].
  * No training and no checkpoint writes.
  */
object EvalRunner {

  def run(args: Array[String]): Unit = {
    val config = EvalConfigParser.parse(args)
    val challengerPath = Path.of(config.challengerPath)
    val opponentPath = Path.of(config.opponentPath)

    if (!Files.exists(challengerPath)) {
      System.err.println(s"Challenger model not found: $challengerPath")
      sys.exit(1)
    }
    if (!Files.exists(opponentPath)) {
      System.err.println(s"Opponent model not found: $opponentPath")
      sys.exit(1)
    }

    val backend = MlBackend.fromEnvOrDefault
    val encoder = ZeroEncoder(config.boardSize)

    println(
      s"=== ScalphaGoZero eval board=${config.boardSize} blocks=${config.blocks} " +
        s"rounds=${config.roundsPerMove} games=${config.games} ==="
    )
    println(s"challenger=$challengerPath")
    println(s"opponent=$opponentPath")
    System.out.flush()

    val (challenger, opponent) = backend match {
      case MlBackend.Storch =>
        // Two CUDA nets crash this LibTorch build while the state dict is applied.
        // CPU uses the same weights, so the win rate is the measurement we can finish.
        StorchPolicyValueModel.loadPair(challengerPath, opponentPath, Some(ComputeDevice.Cpu))
      case MlBackend.Dl4j =>
        throw new UnsupportedOperationException(
          "DL4J backend removed from the main classpath. Use the Storch checkpoints."
        )
    }

    val result = StrengthProxy.evaluate(
      challengerModel = challenger,
      opponentModel = opponent,
      encoder = encoder,
      games = config.games,
      roundsPerMove = config.roundsPerMove,
      seed = config.seed
    )

    println(
      f"eval done: challengerWins=${result.challengerWins}/${result.games} " +
        f"(${result.winRate * 100}%.1f%%)"
    )
  }
}
