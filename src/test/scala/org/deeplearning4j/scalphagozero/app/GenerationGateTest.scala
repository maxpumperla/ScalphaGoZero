package org.deeplearning4j.scalphagozero.app

import org.scalatest.funspec.AnyFunSpec

class GenerationGateTest extends AnyFunSpec {
  describe("GenerationGate") {
    it("accepts a strictly lower finite loss") {
      assert(GenerationGate.lossDropped(1.5, 1.4))
      assert(!GenerationGate.lossDropped(1.5, 1.5))
      assert(!GenerationGate.lossDropped(1.5, Double.NaN))
    }

    it("promotes only at the required win count") {
      assert(GenerationGate.promote(wins = 26, games = 40, requiredWins = 26))
      assert(!GenerationGate.promote(wins = 25, games = 40, requiredWins = 26))
    }
  }
}