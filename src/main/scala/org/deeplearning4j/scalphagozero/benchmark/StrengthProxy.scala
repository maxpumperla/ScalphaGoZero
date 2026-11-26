package org.deeplearning4j.scalphagozero.benchmark

import org.deeplearning4j.nn.graph.ComputationGraph
import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.board.{ BlackPlayer, WhitePlayer }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.scoring.GameResult.DEFAULT_KOMI
import org.deeplearning4j.scalphagozero.simulation.ZeroSimulator

import scala.util.Random

/**
  * Play a fixed number of games between a challenger model and a frozen opponent checkpoint.
  * Colors alternate so win rate is not biased by komi / first-move advantage alone.
  */
object StrengthProxy {

  def evaluate(
      challengerModel: ComputationGraph,
      opponentModel: ComputationGraph,
      encoder: ZeroEncoder,
      games: Int,
      roundsPerMove: Int,
      seed: Long
  ): StrengthProxyResult = {
    val rnd = new Random(seed)
    var challengerWins = 0
    var opponentWins = 0

    for (i <- 0 until games) {
      val challengerAsBlack = i % 2 == 0
      val blackModel = if (challengerAsBlack) challengerModel else opponentModel
      val whiteModel = if (challengerAsBlack) opponentModel else challengerModel

      // Distinct Random instances so both agents can draw without sharing mutable state races.
      val blackAgent = new ZeroAgent(blackModel, encoder, roundsPerMove, rand = new Random(rnd.nextLong()))
      val whiteAgent = new ZeroAgent(whiteModel, encoder, roundsPerMove, rand = new Random(rnd.nextLong()))

      val result =
        ZeroSimulator.simulateGame(blackAgent, whiteAgent, encoder.boardSize, DEFAULT_KOMI, verbose = false)

      val challengerWon =
        (challengerAsBlack && result.winner == BlackPlayer) ||
          (!challengerAsBlack && result.winner == WhitePlayer)

      if (challengerWon) challengerWins += 1 else opponentWins += 1
      println(
        s"strength game ${i + 1}/$games: challenger=${if (challengerAsBlack) "black" else "white"} " +
          s"winner=${result.winner} challengerWon=$challengerWon"
      )
    }

    StrengthProxyResult(games = games, challengerWins = challengerWins, opponentWins = opponentWins)
  }
}
