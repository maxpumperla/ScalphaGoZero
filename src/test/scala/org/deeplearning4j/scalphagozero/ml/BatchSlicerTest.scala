package org.deeplearning4j.scalphagozero.ml

import org.scalatest.funspec.AnyFunSpec

class BatchSlicerTest extends AnyFunSpec {
  describe("BatchSlicer.slice") {
    it("copies a row range of states, policy, and value") {
      val batch = TrainingBatch(
        states = Array(1f, 2f, 3f, 4f, 5f, 6f),
        stateShape = Array(3, 2, 1, 1),
        policyTarget = Array(0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f),
        valueTarget = Array(-1f, 0f, 1f)
      )
      val sliced = BatchSlicer.slice(batch, offset = 1, count = 2)
      assert(sliced.stateShape.toSeq == Seq(2, 2, 1, 1))
      assert(sliced.states.toSeq == Seq(3f, 4f, 5f, 6f))
      assert(sliced.policyTarget.toSeq == Seq(0.3f, 0.4f, 0.5f, 0.6f))
      assert(sliced.valueTarget.toSeq == Seq(0f, 1f))
    }

    it("rejects an empty slice") {
      val batch = TrainingBatch(Array(1f), Array(1, 1, 1, 1), Array(1f), Array(1f))
      intercept[IllegalArgumentException] {
        BatchSlicer.slice(batch, offset = 0, count = 0)
      }
    }
  }
}