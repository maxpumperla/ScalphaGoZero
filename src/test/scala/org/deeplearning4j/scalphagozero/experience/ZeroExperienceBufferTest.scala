package org.deeplearning4j.scalphagozero.experience

import org.scalatest.funspec.AnyFunSpec

class ZeroExperienceBufferTest extends AnyFunSpec {

  private def fillCollector(numDecisions: Int, reward: Float, statePlanes: Int, moves: Int): ZeroExperienceCollector = {
    val c = new ZeroExperienceCollector()
    c.beginEpisode()
    val stateLen = statePlanes * 5 * 5
    for (i <- 1 to numDecisions) {
      val state = Array.fill(stateLen)(i.toFloat)
      val visits = Array.fill(moves)(1f)
      c.recordDecision(state, visits)
    }
    c.completeEpisode(reward)
    c
  }

  describe("ZeroExperienceBuffer.combineExperience") {
    it("concatenates states, visit counts, and rewards along batch dim") {
      val black = fillCollector(2, 1.0f, statePlanes = 11, moves = 26)
      val white = fillCollector(3, -1.0f, statePlanes = 11, moves = 26)

      val combined =
        ZeroExperienceBuffer.combineExperience(List(black, white), stateCHWShape = Array(11, 5, 5))

      assert(combined.stateShape(0) == 5)
      assert(combined.visitShape(0) == 5)
      assert(combined.visitShape(1) == 26)
      assert(combined.rewards.length == 5)

      assert(combined.rewards.toList == List(1.0f, 1.0f, -1.0f, -1.0f, -1.0f))
    }

    it("clears collectors after combining") {
      val a = fillCollector(1, 1.0f, 11, 26)
      val b = fillCollector(1, -1.0f, 11, 26)
      ZeroExperienceBuffer.combineExperience(List(a, b), stateCHWShape = Array(11, 5, 5))
      assert(a.states.isEmpty)
      assert(b.states.isEmpty)
      assert(a.rewards.isEmpty)
      assert(b.rewards.isEmpty)
    }
  }
}
