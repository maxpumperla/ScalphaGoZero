package org.deeplearning4j.scalphagozero.app

import org.scalatest.funspec.AnyFunSpec

import scala.collection.mutable.ArrayBuffer

class TrainerWaveTest extends AnyFunSpec {

  describe("Trainer.nextFitThreshold") {
    it("fits after 8 games and then after 10 when the batch is 5 and waves are 4") {
      var next = 5
      var finished = 0
      val fits = ArrayBuffer.empty[Int]
      def wave(n: Int): Unit = {
        finished += n
        if (finished >= next) {
          fits += finished
          next = Trainer.nextFitThreshold(finished, batchSize = 5)
        }
      }
      wave(4)
      assert(fits.isEmpty)
      wave(4)
      assert(fits.toList == List(8))
      wave(2)
      assert(fits.toList == List(8, 10))
      assert(next == 15)
    }
  }

  describe("Trainer leftover flush") {
    it("fits the mid-batch threshold then flushes remaining episodes at the end") {
      // Mirrors Trainer.runSimulationsAndTrain with episodes=7, batchSize=5, wave=1:
      // fit when finished hits 5; leftover pending after episode 7 forces a second fit.
      val batchSize = 5
      val episodes = 7
      var finished = 0
      var nextFitAt = batchSize
      var pending = 0
      val fits = ArrayBuffer.empty[Int]
      var nextGame = 0
      while (nextGame < episodes) {
        val wave = 1
        pending += wave
        finished += wave
        nextGame += wave
        if (finished >= nextFitAt) {
          fits += finished
          pending = 0
          nextFitAt = Trainer.nextFitThreshold(finished, batchSize)
        }
      }
      if (pending > 0) fits += finished
      assert(fits.toList == List(5, 7))
    }
  }
}
