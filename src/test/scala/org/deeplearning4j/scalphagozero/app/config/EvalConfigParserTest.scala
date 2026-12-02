package org.deeplearning4j.scalphagozero.app.config

import org.scalatest.funspec.AnyFunSpec

class EvalConfigParserTest extends AnyFunSpec {

  describe("EvalConfigParser.parse") {
    it("returns defaults when no args") {
      val cfg = EvalConfigParser.parse(Array.empty)
      assert(cfg == EvalConfig())
    }

    it("applies each override flag") {
      val cfg = EvalConfigParser.parse(
        Array(
          "--challenger",
          "models/challenger.storch",
          "--opponent",
          "models/opponent.storch",
          "--games",
          "8",
          "--rounds",
          "25",
          "--board-size",
          "5",
          "--blocks",
          "2",
          "--seed",
          "42"
        )
      )
      assert(cfg.challengerPath == "models/challenger.storch")
      assert(cfg.opponentPath == "models/opponent.storch")
      assert(cfg.games == 8)
      assert(cfg.roundsPerMove == 25)
      assert(cfg.boardSize == 5)
      assert(cfg.blocks == 2)
      assert(cfg.seed == 42L)
    }

    it("rejects unknown flags") {
      intercept[IllegalArgumentException] {
        EvalConfigParser.parse(Array("--unknown"))
      }
    }

    it("rejects a flag without a value") {
      intercept[IllegalArgumentException] {
        EvalConfigParser.parse(Array("--games"))
      }
    }
  }
}
