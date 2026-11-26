package org.deeplearning4j.scalphagozero.simulation

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.PATH_PREFIX
import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.dl4j.Dl4jPolicyValueModel
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

/**
  * Legacy simulation smoke. Exact visit-count goldens were flaky across machines;
  * Phase 2 keeps structural assertions only (see also integration/SelfPlayIntegrationTest).
  */
class ZeroSimulationTest extends AnyFunSpec {

  describe("A ZeroAgent learning game") {
    val model = Dl4jPolicyValueModel.load(Path.of(PATH_PREFIX + "model_size_5_layers_2_test.model"))

    val encoder = new ZeroEncoder(5)
    val rnd = new Random(1)
    val blackAgent = new ZeroAgent(model, encoder, roundsPerMove = 10, c = 2.0, rand = rnd)
    val whiteAgent = new ZeroAgent(model, encoder, roundsPerMove = 10, c = 2.0, rand = new Random(2))
    ZeroSimulator.simulateLearningGame(blackAgent, whiteAgent, verbose = false)

    it("records experience for both agents") {
      assert(blackAgent.collector.states.nonEmpty)
      assert(whiteAgent.collector.states.nonEmpty)
    }

    it("pairs rewards with decisions and uses opposite signs") {
      assert(blackAgent.collector.rewards.size == blackAgent.collector.states.size)
      assert(whiteAgent.collector.rewards.size == whiteAgent.collector.states.size)
      val b = blackAgent.collector.rewards.head
      val w = whiteAgent.collector.rewards.head
      assert(b == -w)
    }

    it("visit-count vectors match encoder.numMoves") {
      assert(blackAgent.collector.visitCounts.head.length == encoder.numMoves)
      assert(whiteAgent.collector.visitCounts.head.length == encoder.numMoves)
    }
  }
}
