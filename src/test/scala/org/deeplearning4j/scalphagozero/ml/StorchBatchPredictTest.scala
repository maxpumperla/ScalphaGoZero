package org.deeplearning4j.scalphagozero.ml

import org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel
import org.scalatest.funspec.AnyFunSpec

class StorchBatchPredictTest extends AnyFunSpec {

  private val shapeOne = Array(1, 11, 5, 5)

  private def model: StorchPolicyValueModel =
    StorchPolicyValueModel
      .create(blocks = 1, planes = 11, boardSize = 5, device = Some(ComputeDevice.Cpu))
      .asInstanceOf[StorchPolicyValueModel]

  describe("predictBatch") {
    it("matches predict for one row") {
      val m = model
      val state = Array.fill(11 * 5 * 5)(0.1f)
      val single = m.predict(state, shapeOne)
      val batched = m.predictBatch(state, shapeOne)
      assert(batched.length == 1)
      assert(math.abs(single.value - batched.head.value) < 1e-4)
      val l1 = single.policy.zip(batched.head.policy).map { case (a, b) => math.abs(a - b) }.sum
      assert(l1 < 1e-3)
    }

    it("matches four separate predict calls") {
      val m = model
      val rows = (0 until 4).map(i => Array.fill(11 * 5 * 5)((i + 1) * 0.05f)).toArray
      val flat = rows.flatten
      val batched = m.predictBatch(flat, Array(4, 11, 5, 5))
      val singles = rows.map(r => m.predict(r, shapeOne))
      assert(batched.length == 4)
      singles.zip(batched).foreach { case (single, batch) =>
        assert(math.abs(single.value - batch.value) < 1e-4)
        val l1 = single.policy.zip(batch.policy).map { case (a, b) => math.abs(a - b) }.sum
        assert(l1 < 1e-3)
      }
    }
  }
}
