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
}
