package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Files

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

    it("defaults to storch") {
      assert(MlBackend.fromEnvOrDefault == MlBackend.Storch || sys.env.contains("SCALPHAGO_ML_BACKEND"))
    }
  }

  describe("PolicyValueModels") {
    it("creates a Storch model for tiny 5x5 and runs predict") {
      val m = PolicyValueModels.create(MlBackend.Storch, blocks = 1, planes = 11, boardSize = 5)
      val state = Array.fill(1 * 11 * 5 * 5)(0f)
      val pred = m.predict(state, Array(1, 11, 5, 5))
      assert(pred.policy.length == 26)
      assert(!pred.value.isNaN)
      assert(pred.value >= -1.0 && pred.value <= 1.0)
      assert(pred.policy.forall(p => !p.isNaN))
    }

    it("round-trips save/load") {
      val m = PolicyValueModels.create(MlBackend.Storch, blocks = 1, planes = 11, boardSize = 5)
      val tmp = Files.createTempFile("scalphago-storch-", ".storch")
      tmp.toFile.deleteOnExit()
      m.save(tmp)
      val loaded = PolicyValueModels.load(MlBackend.Storch, tmp)
      val state = Array.fill(1 * 11 * 5 * 5)(0.1f)
      val a = m.predict(state, Array(1, 11, 5, 5))
      val b = loaded.predict(state, Array(1, 11, 5, 5))
      assert(math.abs(a.value - b.value) < 1e-4)
      assert(a.policy.zip(b.policy).map { case (x, y) => math.abs(x - y) }.sum < 1e-3)
    }

    it("rejects DL4J backend (removed from classpath)") {
      assertThrows[UnsupportedOperationException] {
        PolicyValueModels.create(MlBackend.Dl4j, blocks = 1, planes = 11, boardSize = 5)
      }
    }
  }
}
