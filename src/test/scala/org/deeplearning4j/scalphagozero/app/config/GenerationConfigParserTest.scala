package org.deeplearning4j.scalphagozero.app.config

import org.scalatest.funspec.AnyFunSpec

class GenerationConfigParserTest extends AnyFunSpec {
  describe("GenerationConfigParser.parse") {
    it("returns the gated-generation defaults") {
      val cfg = GenerationConfigParser.parse(Array.empty)
      assert(cfg.parentPath == "models/model_size_9_layers_3.storch")
      assert(cfg.candidatePath == "models/model_size_9_layers_3_candidate.storch")
      assert(cfg.games == 256)
      assert(cfg.steps == 100)
      assert(cfg.minibatch == 512)
      assert(cfg.learningRate == 0.001)
      assert(cfg.roundsPerMove == 100)
      assert(cfg.parallelGames == 8)
      assert(cfg.evalBatchSize == 16)
    }

    it("applies overrides") {
      val cfg = GenerationConfigParser.parse(
        Array("--parent", "models/promoted/gen.storch", "--games", "8", "--steps", "2", "--lr", "0.001")
      )
      assert(cfg.parentPath == "models/promoted/gen.storch")
      assert(cfg.games == 8)
      assert(cfg.steps == 2)
    }

    it("rejects a candidate path equal to the parent path") {
      intercept[IllegalArgumentException] {
        GenerationConfigParser.parse(
          Array("--parent", "models/same.storch", "--candidate", "models/same.storch")
        )
      }
    }
  }
}