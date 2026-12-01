package org.deeplearning4j.scalphagozero.app.config

import org.scalatest.funspec.AnyFunSpec

class TrainConfigParserTest extends AnyFunSpec {

  describe("TrainConfigParser.parse") {
    it("returns defaults when no args") {
      val cfg = TrainConfigParser.parse(Array.empty)
      assert(cfg == TrainConfig())
    }

    it("applies each override flag") {
      val cfg = TrainConfigParser.parse(
        Array(
          "--board-size",
          "5",
          "--blocks",
          "2",
          "--rounds",
          "25",
          "--episodes",
          "3",
          "--batch",
          "1",
          "--eval-batch",
          "4",
          "--parallel-games",
          "2",
          "--model",
          "models/custom.storch",
          "--seed-model",
          "models/seed.storch",
          "--seed",
          "42"
        )
      )
      assert(cfg.boardSize == 5)
      assert(cfg.blocks == 2)
      assert(cfg.roundsPerMove == 25)
      assert(cfg.episodes == 3)
      assert(cfg.batchSize == 1)
      assert(cfg.evalBatchSize == 4)
      assert(cfg.parallelGames == 2)
      assert(cfg.modelPath == "models/custom.storch")
      assert(cfg.seedModelPath == "models/seed.storch")
      assert(cfg.seed == 42L)
    }

    it("rejects unknown flags") {
      intercept[IllegalArgumentException] {
        TrainConfigParser.parse(Array("--unknown"))
      }
    }

    it("rejects a flag without a value") {
      intercept[IllegalArgumentException] {
        TrainConfigParser.parse(Array("--episodes"))
      }
    }
  }
}
