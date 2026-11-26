package org.deeplearning4j.scalphagozero.integration

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.PATH_PREFIX
import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.board._
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.PolicyValueModel
import org.deeplearning4j.scalphagozero.ml.dl4j.Dl4jPolicyValueModel
import org.deeplearning4j.scalphagozero.scoring.GameResult
import org.deeplearning4j.scalphagozero.scoring.GameResult.DEFAULT_KOMI

import scala.collection.mutable.ListBuffer
import scala.util.Random

/** Shared helpers for Phase 2 integration / smoke tests. */
object IntegrationFixtures {

  val TestModelPath: String = PATH_PREFIX + "model_size_5_layers_2_test.model"
  val ProductionModelPath: String = "models/model_size_5_layers_2.model"

  def loadTestModel(): PolicyValueModel =
    Dl4jPolicyValueModel.load(Path.of(TestModelPath))

  def loadOrCreateAgents(
      roundsPerMove: Int,
      seed: Long
  ): (ZeroEncoder, ZeroAgent, ZeroAgent, PolicyValueModel) = {
    val encoder = ZeroEncoder(5)
    val model = loadTestModel()
    val black = new ZeroAgent(model, encoder, roundsPerMove, rand = new Random(seed))
    val white = new ZeroAgent(model, encoder, roundsPerMove, rand = new Random(seed + 1))
    (encoder, black, white, model)
  }

  final case class PlayedGame(
      result: GameResult,
      moves: Seq[(Player, Move)],
      illegalAttempts: Int,
      forcedPasses: Int
  )

  /**
    * Play one learning game while validating each selected move.
    * Mirrors ZeroSimulator.simulateLearningGame but records legality for assertions.
    */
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

  /** Snapshot a subset of model parameters for before/after comparison (DL4J only). */
  def paramFingerprint(model: PolicyValueModel): Array[Double] =
    model match {
      case d: Dl4jPolicyValueModel =>
        val params = d.graph.params()
        val n = math.min(64, params.length().toInt)
        Array.tabulate(n)(i => params.getDouble(i.toLong))
      case _ =>
        Array.emptyDoubleArray
    }
}
