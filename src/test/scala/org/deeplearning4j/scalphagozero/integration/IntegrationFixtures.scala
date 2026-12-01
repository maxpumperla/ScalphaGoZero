package org.deeplearning4j.scalphagozero.integration

import java.nio.file.{Files, Path}

import org.deeplearning4j.scalphagozero.PATH_PREFIX
import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.board._
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.PolicyValueModel
import org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel
import org.deeplearning4j.scalphagozero.scoring.GameResult
import org.deeplearning4j.scalphagozero.scoring.GameResult.DEFAULT_KOMI

import scala.collection.mutable.ListBuffer
import scala.util.Random

/** Shared helpers for integration / smoke tests (Storch checkpoints). */
object IntegrationFixtures {

  val TestModelPath: String = PATH_PREFIX + "model_size_5_layers_2_test.storch"
  val ProductionModelPath: String = "models/model_size_5_layers_2.storch"

  /** Load the frozen test checkpoint, creating it once if missing. Serialized via Storch native lock. */
  def loadTestModel(): PolicyValueModel = {
    val path = Path.of(TestModelPath)
    if (!Files.exists(path)) {
      Files.createDirectories(path.getParent)
      val fresh = StorchPolicyValueModel.create(blocks = 2, planes = 11, boardSize = 5)
      fresh.save(path)
    }
    StorchPolicyValueModel.load(path)
  }

  def loadOrCreateAgents(
      roundsPerMove: Int,
      seed: Long
  ): (ZeroEncoder, ZeroAgent, ZeroAgent, PolicyValueModel) = {
    val encoder = ZeroEncoder(5)
    val model = loadTestModel()
    // Eval settings for deterministic integration smokes; Demo/Benchmark use forSelfPlay.
    val black = ZeroAgent.forEval(model, encoder, roundsPerMove, rand = new Random(seed))
    val white = ZeroAgent.forEval(model, encoder, roundsPerMove, rand = new Random(seed + 1))
    (encoder, black, white, model)
  }

  final case class PlayedGame(
      result: GameResult,
      moves: Seq[(Player, Move)],
      illegalAttempts: Int,
      forcedPasses: Int
  )

  def playLearningGameValidating(
      blackAgent: ZeroAgent,
      whiteAgent: ZeroAgent,
      komi: Float = DEFAULT_KOMI,
      maxMoves: Int = 200
  ): PlayedGame = {
    val boardSize = blackAgent.encoder.boardSize
    val agents: Map[Player, ZeroAgent] = Map(BlackPlayer -> blackAgent, WhitePlayer -> whiteAgent)

    blackAgent.collector.beginEpisode()
    whiteAgent.collector.beginEpisode()

    var game = GameState.newGame(boardSize)
    val moves = ListBuffer.empty[(Player, Move)]
    var illegalAttempts = 0
    var forcedPasses = 0
    var invalidStreak = 0

    while (!game.isOver && moves.size < maxMoves) {
      val player = game.nextPlayer
      val move = agents(player).selectMove(game)
      if (game.isValidMove(move)) {
        invalidStreak = 0
        moves += ((player, move))
        game = game.applyMove(move)
      } else {
        illegalAttempts += 1
        invalidStreak += 1
        if (invalidStreak >= 5) {
          forcedPasses += 1
          moves += ((player, Move.Pass))
          game = game.applyMove(Move.Pass)
          invalidStreak = 0
        }
      }
    }

    val result = game.gameResult(komi).getOrElse {
      game = game.applyMove(Move.Pass).applyMove(Move.Pass)
      game.gameResult(komi).get
    }

    result.winner match {
      case BlackPlayer =>
        blackAgent.collector.completeEpisode(1f)
        whiteAgent.collector.completeEpisode(-1f)
      case WhitePlayer =>
        blackAgent.collector.completeEpisode(-1f)
        whiteAgent.collector.completeEpisode(1f)
    }

    PlayedGame(result, moves.toList, illegalAttempts, forcedPasses)
  }

  def paramFingerprint(model: PolicyValueModel): Array[Double] =
    model match {
      case s: StorchPolicyValueModel => s.paramFingerprint()
      case _                         => Array.emptyDoubleArray
    }
}
