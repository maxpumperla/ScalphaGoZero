package org.deeplearning4j.scalphagozero.benchmark

import org.scalatest.funspec.AnyFunSpec

class BenchmarkConfigTest extends AnyFunSpec {

  describe("BenchmarkConfig.byName") {
    it("resolves official configs") {
      assert(BenchmarkConfig.byName("A").episodes == 20)
      assert(BenchmarkConfig.byName("b").roundsPerMove == 100)
      assert(BenchmarkConfig.byName("smoke").episodes == 2)
    }

    it("rejects unknown names") {
      intercept[IllegalArgumentException] {
        BenchmarkConfig.byName("Z")
      }
    }
  }

  describe("BenchmarkRunner.parseArgs") {
    it("defaults to smoke when no args") {
      assert(BenchmarkRunner.parseArgs(Array.empty).name == "smoke")
    }

    it("applies overrides on top of a named config") {
      val cfg = BenchmarkRunner.parseArgs(Array("--config", "A", "--episodes", "3", "--eval-games", "0"))
      assert(cfg.name == "A")
      assert(cfg.episodes == 3)
      assert(cfg.evalGames == 0)
      assert(cfg.roundsPerMove == 50)
    }

    it("rejects unknown flags") {
      val ex = intercept[IllegalArgumentException] {
        BenchmarkRunner.parseArgs(Array("--not-a-real-flag", "1"))
      }
      assert(ex.getMessage.contains("Unknown benchmark argument"))
    }
  }
}
