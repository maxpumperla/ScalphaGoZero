package org.deeplearning4j.scalphagozero.app

/** Decisions the generation script can make without loading a network. */
object GenerationGate {

  def lossDropped(first: Double, last: Double): Boolean =
    java.lang.Double.isFinite(first) && java.lang.Double.isFinite(last) && last < first

  def promote(wins: Int, games: Int, requiredWins: Int): Boolean = {
    require(games > 0, "games must be positive")
    require(requiredWins >= 0 && requiredWins <= games, s"requiredWins $requiredWins not in 0..$games")
    wins >= requiredWins
  }
}