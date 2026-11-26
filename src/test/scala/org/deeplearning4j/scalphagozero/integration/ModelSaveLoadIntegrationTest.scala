package org.deeplearning4j.scalphagozero.integration

import java.nio.file.Files

import org.deeplearning4j.scalphagozero.board.GameState
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.experience.ZeroExperienceBuffer
import org.deeplearning4j.scalphagozero.ml.MlBackend
import org.deeplearning4j.scalphagozero.ml.PolicyValueModels
import org.scalatest.funspec.AnyFunSpec

/**
  * Phase 2: brief train → save → reload → outputs stay close.
  */
class ModelSaveLoadIntegrationTest extends AnyFunSpec {

  describe("Model save/load round-trip") {
    val rounds = 5
    val (encoder, black, white, model) = IntegrationFixtures.loadOrCreateAgents(rounds, seed = 99L)
    IntegrationFixtures.playLearningGameValidating(black, white)
    val experience = ZeroExperienceBuffer.combineExperience(
      List(black.retrieveAndClearCollector(), white.retrieveAndClearCollector()),
      stateCHWShape = Array(encoder.numPlanes, encoder.boardSize, encoder.boardSize)
    )
    black.train(experience)

    val probe = encoder.encode(GameState.newGame(5))
    val before = model.predict(probe, encoder.encodeShape)

    val tmp = Files.createTempFile("scalphago-roundtrip-", ".storch")
    tmp.toFile.deleteOnExit()
    model.save(tmp)

    val reloaded = PolicyValueModels.load(MlBackend.Storch, tmp)
    val after = reloaded.predict(probe, encoder.encodeShape)

    it("reloaded policy head matches saved model") {
      val diff = before.policy.zip(after.policy).map { case (a, b) => math.abs(a - b) }.sum
      assert(diff < 1e-5, s"policy L1 diff=$diff")
    }

    it("reloaded value head matches saved model") {
      assert(math.abs(before.value - after.value) < 1e-5)
    }

    it("encoder still matches 5x5 ZeroEncoder contract") {
      assert(encoder.numMoves == 26)
      assert(ZeroEncoder(5).numPlanes == 11)
    }
  }
}
