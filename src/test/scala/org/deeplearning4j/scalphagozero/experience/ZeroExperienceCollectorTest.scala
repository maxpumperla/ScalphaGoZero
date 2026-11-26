package org.deeplearning4j.scalphagozero.experience

import org.nd4j.linalg.factory.Nd4j
import org.scalatest.funspec.AnyFunSpec

class ZeroExperienceCollectorTest extends AnyFunSpec {

  private def state(tag: Double) = Nd4j.create(Array(tag)).reshape(1, 1)
  private def visits(n: Int) = Nd4j.ones(1, n)

  describe("ZeroExperienceCollector episode lifecycle") {
    it("keeps recordDecision local until completeEpisode") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0), visits(3))
      c.recordDecision(state(2.0), visits(3))
      assert(c.states.isEmpty)
      assert(c.visitCounts.isEmpty)
      assert(c.rewards.isEmpty)
    }

    it("completeEpisode copies decisions and repeats the reward") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0), visits(4))
      c.recordDecision(state(2.0), visits(4))
      c.recordDecision(state(3.0), visits(4))
      c.completeEpisode(Nd4j.scalar(1.0))

      assert(c.states.size == 3)
      assert(c.visitCounts.size == 3)
      assert(c.rewards.size == 3)
      assert(c.rewards.forall(_.getDouble(0.toLong) == 1.0))
    }

    it("appends a second episode with opposite reward polarity") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0), visits(2))
      c.completeEpisode(Nd4j.scalar(1.0))

      c.beginEpisode()
      c.recordDecision(state(2.0), visits(2))
      c.recordDecision(state(3.0), visits(2))
      c.completeEpisode(Nd4j.scalar(-1.0))

      assert(c.states.size == 3)
      assert(c.rewards.map(_.getDouble(0.toLong)).toList == List(1.0, -1.0, -1.0))
    }

    it("beginEpisode clears in-flight decisions but not completed ones") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0), visits(2))
      c.completeEpisode(Nd4j.scalar(1.0))
      c.beginEpisode()
      c.recordDecision(state(9.0), visits(2))
      c.beginEpisode() // abandon in-flight
      assert(c.states.size == 1)
      c.completeEpisode(Nd4j.scalar(-1.0))
      assert(c.states.size == 1) // nothing new recorded after abandoned episode
      assert(c.rewards.head.getDouble(0.toLong) == 1.0)
    }

    it("clearAllBuffers empties completed and episode buffers") {
      val c = new ZeroExperienceCollector()
      c.beginEpisode()
      c.recordDecision(state(1.0), visits(2))
      c.completeEpisode(Nd4j.scalar(1.0))
      c.clearAllBuffers()
      assert(c.states.isEmpty)
      assert(c.visitCounts.isEmpty)
      assert(c.rewards.isEmpty)
    }
  }
}
