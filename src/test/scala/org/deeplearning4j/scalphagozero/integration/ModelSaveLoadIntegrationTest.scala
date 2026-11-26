package org.deeplearning4j.scalphagozero.integration

import java.nio.file.Files

import org.deeplearning4j.nn.graph.ComputationGraph
import org.deeplearning4j.scalphagozero.board.GameState
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.experience.ZeroExperienceBuffer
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
      List(black.retrieveAndClearCollector(), white.retrieveAndClearCollector())
    )
    black.train(experience)

    val probe = encoder.encode(GameState.newGame(5))
    val beforeOut = model.output(probe)
    val beforePolicy = beforeOut(0).dup()
    val beforeValue = beforeOut(1).dup()

    val tmp = Files.createTempFile("scalphago-roundtrip-", ".model").toFile
    tmp.deleteOnExit()
    model.save(tmp, true)

    val reloaded = ComputationGraph.load(tmp, true)
    val afterOut = reloaded.output(probe)

    it("reloaded policy head matches saved model") {
      val diff = beforePolicy.sub(afterOut(0)).norm2Number().doubleValue()
      assert(diff < 1e-5, s"policy L2 diff=$diff")
    }

    it("reloaded value head matches saved model") {
      val diff = beforeValue.sub(afterOut(1)).norm2Number().doubleValue()
      assert(diff < 1e-5, s"value L2 diff=$diff")
    }

    it("encoder still matches 5x5 ZeroEncoder contract") {
      assert(encoder.numMoves == 26)
      assert(ZeroEncoder(5).numPlanes == 11)
    }
  }
}
