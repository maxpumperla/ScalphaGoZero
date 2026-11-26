package org.deeplearning4j.scalphagozero.integration

import org.deeplearning4j.scalphagozero.board.Move
import org.deeplearning4j.scalphagozero.experience.ZeroExperienceBuffer
import org.scalatest.funspec.AnyFunSpec

/**
  * Phase 2: self-play smoke. Prefer filing bugs over brittle golden vectors.
  */
class SelfPlayIntegrationTest extends AnyFunSpec {

  describe("Self-play learning game smoke (5x5, tiny MCTS)") {
    val rounds = 5
    val (encoder, black, white, _) = IntegrationFixtures.loadOrCreateAgents(rounds, seed = 42L)
    val played = IntegrationFixtures.playLearningGameValidating(black, white)

    it("terminates with a winner") {
      assert(played.result.winner != null)
      assert(played.moves.nonEmpty)
    }

    it("does not rely on forced passes from illegal move streaks") {
      // If this fails, open a bug: agent repeatedly proposes illegal moves.
      assert(played.forcedPasses == 0, s"forcedPasses=${played.forcedPasses} illegalAttempts=${played.illegalAttempts}")
      assert(played.illegalAttempts == 0, s"illegalAttempts=${played.illegalAttempts}")
    }

    it("never selects Resign during self-play smoke") {
      assert(!played.moves.exists(_._2 == Move.Resign))
    }

    it("records non-empty experience for both colors") {
      assert(black.collector.states.nonEmpty)
      assert(white.collector.states.nonEmpty)
      assert(black.collector.visitCounts.nonEmpty)
      assert(white.collector.visitCounts.nonEmpty)
      assert(black.collector.rewards.nonEmpty)
      assert(white.collector.rewards.nonEmpty)
    }

    it("experience tensors match encoder / policy head shapes") {
      val state = black.collector.states.head
      val visits = black.collector.visitCounts.head
      assert(state.shape().sameElements(Array(1L, encoder.numPlanes.toLong, 5L, 5L)) ||
        state.shape().mkString(",") == s"1,${encoder.numPlanes},5,5")
      assert(visits.shape()(1) == encoder.numMoves)
      assert(black.collector.rewards.size == black.collector.states.size)
      assert(white.collector.rewards.size == white.collector.states.size)
    }

    it("rewards are consistent opposite polarities across colors") {
      val blackR = black.collector.rewards.head.getDouble(0.toLong)
      val whiteR = white.collector.rewards.head.getDouble(0.toLong)
      assert(blackR == -whiteR)
      assert(Set(1.0, -1.0).contains(blackR))
    }

    it("combineExperience yields a trainable batch") {
      val combined = ZeroExperienceBuffer.combineExperience(
        List(black.retrieveAndClearCollector(), white.retrieveAndClearCollector())
      )
      assert(combined.states.shape()(0) >= 2)
      assert(combined.visitCounts.shape()(1) == encoder.numMoves)
      assert(combined.rewards.length() == combined.states.shape()(0))
    }
  }
}
