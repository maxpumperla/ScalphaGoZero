package org.deeplearning4j.scalphagozero.experience

import org.scalatest.funspec.AnyFunSpec

class ZeroExperienceCollectorTest extends AnyFunSpec {

  private def state(tag: Float) = Array(tag)
  private def visits(n: Int) = Array.fill(n)(1f)

  describe("ZeroExperienceCollector episode lifecycle") {
    it("keeps recordDecision local until completeEpisode") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0f), visits(3))
      c.recordDecision(state(2.0f), visits(3))
      assert(c.states.isEmpty)
      assert(c.visitCounts.isEmpty)
      assert(c.rewards.isEmpty)
    }

    it("completeEpisode copies decisions and repeats the reward") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0f), visits(4))
      c.recordDecision(state(2.0f), visits(4))
      c.recordDecision(state(3.0f), visits(4))
      c.completeEpisode(1.0f)

      assert(c.states.size == 3)
      assert(c.visitCounts.size == 3)
      assert(c.rewards.size == 3)
      assert(c.rewards.forall(_ == 1.0f))
    }

    it("appends a second episode with opposite reward polarity") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0f), visits(2))
      c.completeEpisode(1.0f)

      c.beginEpisode()
      c.recordDecision(state(2.0f), visits(2))
      c.recordDecision(state(3.0f), visits(2))
      c.completeEpisode(-1.0f)

      assert(c.states.size == 3)
      assert(c.rewards.toList == List(1.0f, -1.0f, -1.0f))
    }

    it("beginEpisode clears in-flight decisions but not completed ones") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0f), visits(2))
      c.completeEpisode(1.0f)
      c.beginEpisode()
      c.recordDecision(state(9.0f), visits(2))
      c.beginEpisode() // abandon in-flight
      assert(c.states.size == 1)
      c.completeEpisode(-1.0f)
      assert(c.states.size == 1) // nothing new recorded after abandoned episode
      assert(c.rewards.head == 1.0f)
    }

    it("clearAllBuffers empties completed and episode buffers") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0f), visits(2))
      c.completeEpisode(1.0f)
      c.clearAllBuffers()
      assert(c.states.isEmpty)
      assert(c.visitCounts.isEmpty)
      assert(c.rewards.isEmpty)
    }
  }
}
