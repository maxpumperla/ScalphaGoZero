package org.deeplearning4j.scalphagozero.experience

import org.scalatest.funspec.AnyFunSpec

class ExperienceTargetsTest extends AnyFunSpec {
  describe("ExperienceTargets.toBatch") {
    it("normalizes each visit row and keeps rewards") {
      val buffer = ZeroExperienceBuffer(
        states = Array(1f, 2f, 3f, 4f),
        stateShape = Array(2, 1, 2, 1),
        visitCounts = Array(1f, 1f, 0f, 3f),
        visitShape = Array(2, 2),
        rewards = Array(1f, -1f)
      )
      val batch = ExperienceTargets.toBatch(buffer)
      assert(batch.policyTarget.toSeq == Seq(0.5f, 0.5f, 0f, 1f))
      assert(batch.valueTarget.toSeq == Seq(1f, -1f))
      assert(batch.stateShape.toSeq == Seq(2, 1, 2, 1))
    }
  }
}