package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Files

import org.scalatest.funspec.AnyFunSpec

class PolicyValueModelsTest extends AnyFunSpec {

  // One tiny Dual-ResNet for the suite — repeated creates/loads exhaust JavaCPP native memory.
  private lazy val tiny: PolicyValueModel =
    PolicyValueModels.create(MlBackend.Storch, blocks = 1, planes = 11, boardSize = 5)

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
      val state = Array.fill(1 * 11 * 5 * 5)(0f)
      val pred = tiny.predict(state, Array(1, 11, 5, 5))
      assert(pred.policy.length == 26)
      assert(!pred.value.isNaN)
      assert(pred.value >= -1.0 && pred.value <= 1.0)
      assert(pred.policy.forall(p => !p.isNaN))
    }

    it("round-trips save/load and rejects mismatched board shape on loaded model") {
      val tmp = Files.createTempFile("scalphago-storch-", ".storch")
      tmp.toFile.deleteOnExit()
      tiny.save(tmp)
      val loaded = PolicyValueModels.load(MlBackend.Storch, tmp)
      val state = Array.fill(1 * 11 * 5 * 5)(0.1f)
      val a = tiny.predict(state, Array(1, 11, 5, 5))
      val b = loaded.predict(state, Array(1, 11, 5, 5))
      assert(math.abs(a.value - b.value) < 1e-4)
      assert(a.policy.zip(b.policy).map { case (x, y) => math.abs(x - y) }.sum < 1e-3)

      val wrong = Array.fill(1 * 11 * 9 * 9)(0f)
      val ex = intercept[IllegalArgumentException] {
        loaded.predict(wrong, Array(1, 11, 9, 9))
      }
      assert(ex.getMessage.contains("boardSize"))
    }

    it("rejects DL4J backend (removed from classpath)") {
      assertThrows[UnsupportedOperationException] {
        PolicyValueModels.create(MlBackend.Dl4j, blocks = 1, planes = 11, boardSize = 5)
      }
    }

    it("rejects predict with mismatched board size in shape") {
      val state = Array.fill(1 * 11 * 9 * 9)(0f)
      val ex = intercept[IllegalArgumentException] {
        tiny.predict(state, Array(1, 11, 9, 9))
      }
      assert(ex.getMessage.contains("boardSize"))
    }

    it("rejects fit with wrong policyTarget length") {
      val n = 1
      val states = Array.fill(n * 11 * 5 * 5)(0f)
      val batch = TrainingBatch(
        states = states,
        stateShape = Array(n, 11, 5, 5),
        policyTarget = Array.fill(10)(0f), // wrong length (expect 26)
        valueTarget = Array(0f)
      )
      val ex = intercept[IllegalArgumentException] {
        tiny.fit(batch)
      }
      assert(ex.getMessage.contains("policyTarget"))
    }

    it("rejects load of checkpoint with bad magic") {
      val tmp = Files.createTempFile("scalphago-bad-magic-", ".storch")
      tmp.toFile.deleteOnExit()
      val out = new java.io.DataOutputStream(new java.io.FileOutputStream(tmp.toFile))
      try out.writeUTF("not-a-valid-magic")
      finally out.close()
      val ex = intercept[IllegalArgumentException] {
        PolicyValueModels.load(MlBackend.Storch, tmp)
      }
      assert(ex.getMessage.toLowerCase.contains("magic"))
    }
  }
}
