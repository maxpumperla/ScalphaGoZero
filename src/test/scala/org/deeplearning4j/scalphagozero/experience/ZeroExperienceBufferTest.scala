package org.deeplearning4j.scalphagozero.experience

import org.nd4j.linalg.factory.Nd4j
import org.scalatest.funspec.AnyFunSpec

class ZeroExperienceBufferTest extends AnyFunSpec {

  private def fillCollector(numDecisions: Int, reward: Double, statePlanes: Int, moves: Int)
    : ZeroExperienceCollector = {
    val c = new ZeroExperienceCollector()
    c.beginEpisode()
    for (i <- 1 to numDecisions) {
      val state = Nd4j.ones(1, statePlanes, 5, 5).mul(i.toDouble)
      val visits = Nd4j.ones(1, moves)
      c.recordDecision(state, visits)
    }
    c.completeEpisode(Nd4j.scalar(reward))
    c
  }

  describe("ZeroExperienceBuffer.combineExperience") {
    it("concatenates states, visit counts, and rewards along batch dim") {
      val black = fillCollector(2, 1.0, statePlanes = 11, moves = 26)
      val white = fillCollector(3, -1.0, statePlanes = 11, moves = 26)

      val combined = ZeroExperienceBuffer.combineExperience(List(black, white))

      assert(combined.states.shape()(0) == 5)
      assert(combined.visitCounts.shape()(0) == 5)
      assert(combined.visitCounts.shape()(1) == 26)
      assert(combined.rewards.length() == 5)

      val rewardList = (0 until 5).map(i => combined.rewards.getDouble(i.toLong)).toList
      assert(rewardList == List(1.0, 1.0, -1.0, -1.0, -1.0))
    }

    it("clears collectors after combining") {
      val a = fillCollector(1, 1.0, 11, 26)
      val b = fillCollector(1, -1.0, 11, 26)
      ZeroExperienceBuffer.combineExperience(List(a, b))
      assert(a.states.isEmpty)
      assert(b.states.isEmpty)
      assert(a.rewards.isEmpty)
      assert(b.rewards.isEmpty)
    }
  }
}
