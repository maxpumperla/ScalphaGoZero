package org.deeplearning4j.scalphagozero.simulation

import org.deeplearning4j.scalphagozero.agents.{ Agent, ZeroAgent }
import org.deeplearning4j.scalphagozero.board._
import org.deeplearning4j.scalphagozero.scoring.GameResult
import GameResult.DEFAULT_KOMI

/**
  * Simulate a game between two player agents.
  *
  * @author Max Pumperla
  */
object ZeroSimulator {

  val DEBUG = false

  def simulateGame(
      blackAgent: Agent,
      whiteAgent: Agent,
      boardSize: Int,
      komi: Float = DEFAULT_KOMI,
      verbose: Boolean = true
  ): GameResult = {

    val game = GameState.newGame(boardSize)
    val agents: Map[Player, Agent] = Map(BlackPlayer -> blackAgent, WhitePlayer -> whiteAgent)

    val (gameResult, _) = doSimulation(game, agents, komi, verbose)
    if (verbose) println(gameResult.toDebugString)
    gameResult
  }

  /**
    * Two agents play against each other and the collectors accumulate the knowledge gained
    * so that it can later be used for training.
    *
    * Uses [[GameResult.recommendedKomi]] when `komi` is left at the sentinel default so 5×5/9×9
    * self-play is not dominated by 19×19-sized komi. Opening Pass–Pass games are discarded
    * (no reward commit) so they cannot poison the policy.
    */
  def simulateLearningGame(
      blackAgent: ZeroAgent,
      whiteAgent: ZeroAgent,
      komi: Float = Float.NaN,
      verbose: Boolean = true
  ): Unit = {

    val encoder = blackAgent.encoder
    val boardSize = encoder.boardSize
    val effectiveKomi =
      if (komi.isNaN) GameResult.recommendedKomi(boardSize) else komi

    val blackCollector = blackAgent.collector
    val whiteCollector = whiteAgent.collector

    val game = GameState.newGame(boardSize)
    val agents: Map[Player, Agent] = Map(
      BlackPlayer -> blackAgent,
      WhitePlayer -> whiteAgent
    )

    blackCollector.beginEpisode()
    whiteCollector.beginEpisode()

    val (gameResult, finalState) = doSimulation(game, agents, effectiveKomi, verbose)

    if (isOpeningDoublePass(finalState)) {
      if (verbose) println(">>> Discarding opening Pass–Pass (no training signal).")
      blackCollector.abandonEpisode()
      whiteCollector.abandonEpisode()
      return
    }

    gameResult.winner match {
      case BlackPlayer =>
        blackCollector.completeEpisode(1f)
        whiteCollector.completeEpisode(-1f)
      case WhitePlayer =>
        blackCollector.completeEpisode(-1f)
        whiteCollector.completeEpisode(1f)
    }
  }

  /**
    * True when the game was empty-board Black Pass, White Pass (the self-play collapse pattern).
    * Longer games that merely *end* with two passes are not treated as trivial.
    */
  def isOpeningDoublePass(finalState: GameState): Boolean = {
    if (!finalState.isOver) return false
    val last = finalState.lastMove
    val prev = finalState.previousState
    val secondLast = prev.flatMap(_.lastMove)
    val beforeThat = prev.flatMap(_.previousState)
    last.contains(Move.Pass) &&
    secondLast.contains(Move.Pass) &&
    beforeThat.exists(_.lastMove.isEmpty) &&
    beforeThat.exists(_.previousState.isEmpty)
  }

  /** The 2 agents play a game against either other */
  private def doSimulation(
      initialState: GameState,
      agents: Map[Player, Agent],
      komi: Float,
      verbose: Boolean
  ): (GameResult, GameState) = {
    if (verbose) println(">>> Starting a new game.")
    var game = initialState
    var invalidStreak = 0
    while (!game.isOver) {
      val nextMove = agents(game.nextPlayer).selectMove(game)

      if (game.isValidMove(nextMove)) {
        invalidStreak = 0
        if (verbose) println(game.nextPlayer.toString + " " + nextMove.toString)
        game = game.applyMove(nextMove)
        if (verbose) println(game.board)
      } else {
        invalidStreak += 1
        if (verbose)
          println(game.nextPlayer.toString + " made an invalid move: " + nextMove.toString + ". Try again.")
        // Avoid hanging the benchmark if an agent repeatedly returns illegal moves.
        if (invalidStreak >= 5) {
          if (verbose) println("Too many invalid moves; forcing pass.")
          game = game.applyMove(Move.Pass)
          invalidStreak = 0
        }
      }
    }
    if (verbose) {
      println(">>> Simulation finished.")
      println()
    }
    (game.gameResult(komi).get, game)
  }
}
