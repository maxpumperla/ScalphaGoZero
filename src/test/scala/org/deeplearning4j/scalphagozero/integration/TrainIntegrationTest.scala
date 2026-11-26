package org.deeplearning4j.scalphagozero.integration

import org.deeplearning4j.scalphagozero.experience.ZeroExperienceBuffer
import org.scalatest.funspec.AnyFunSpec

/**
  * Phase 2: one combined experience batch must produce a finite weight update.
  */
class TrainIntegrationTest extends AnyFunSpec {

  describe("Train smoke after one self-play game") {
    val rounds = 5
    val (encoder, black, white, model) = IntegrationFixtures.loadOrCreateAgents(rounds, seed = 7L)
    val played = IntegrationFixtures.playLearningGameValidating(black, white)
    assume(played.illegalAttempts == 0)

    val before = IntegrationFixtures.paramFingerprint(model)
    val experience = ZeroExperienceBuffer.combineExperience(
      List(black.retrieveAndClearCollector(), white.retrieveAndClearCollector()),
      stateCHWShape = Array(encoder.numPlanes, encoder.boardSize, encoder.boardSize)
    )

    it("combined batch is non-empty") {
      assert(experience.stateShape(0) > 0)
      assert(experience.visitShape(1) == encoder.numMoves)
    }

    it("model.fit completes and changes parameters without NaNs") {
      black.train(experience)
      val after = IntegrationFixtures.paramFingerprint(model)
      assert(before.length == after.length)
      assert(after.forall(v => !v.isNaN && !v.isInfinity))
      assert(before.toSeq != after.toSeq, "expected at least one parameter to change after fit")
    }
  }
}
