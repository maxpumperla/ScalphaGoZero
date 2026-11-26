package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Path

import org.scalatest.funspec.AnyFunSpec

class PolicyValueModelsTest extends AnyFunSpec {

  describe("MlBackend") {
    it("parses dl4j and storch") {
      assert(MlBackend.fromString("dl4j") == MlBackend.Dl4j)
      assert(MlBackend.fromString("STORCH") == MlBackend.Storch)
    }

    it("rejects unknown names") {
      assertThrows[IllegalArgumentException](MlBackend.fromString("djl"))
    }
  }

  describe("PolicyValueModels") {
    it("creates a DL4J model for tiny 5x5") {
      val m = PolicyValueModels.create(MlBackend.Dl4j, blocks = 1, planes = 11, boardSize = 5)
      val state = Array.fill(1 * 11 * 5 * 5)(0f)
      val pred = m.predict(state, Array(1, 11, 5, 5))
      assert(pred.policy.length == 26)
      assert(!pred.value.isNaN)
    }

    it("fails fast for Storch until natives are enabled") {
      val ex = intercept[UnsupportedOperationException] {
        PolicyValueModels.create(MlBackend.Storch, blocks = 1, planes = 11, boardSize = 5)
      }
      assert(ex.getMessage.toLowerCase.contains("storch"))
    }

    it("fails fast loading Storch checkpoints") {
      assertThrows[UnsupportedOperationException] {
        PolicyValueModels.load(MlBackend.Storch, Path.of("models/missing.storch"))
      }
    }
  }
}
