package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Path
import java.util.concurrent.ConcurrentLinkedQueue

import org.scalatest.funspec.AnyFunSpec

import scala.collection.mutable.ArrayBuffer

class InferenceServiceTest extends AnyFunSpec {

  private def recordingModel(batches: ArrayBuffer[Int], sleepMs: Long = 0L, fail: Boolean = false): PolicyValueModel =
    new PolicyValueModel {
      override def predict(state: Array[Float], shape: Array[Int]): Prediction =
        Prediction(Array(1.0), 0.0)
      override def predictBatch(states: Array[Float], shape: Array[Int]): Array[Prediction] = {
        batches += shape(0)
        if (sleepMs > 0) Thread.sleep(sleepMs)
        if (fail) throw new RuntimeException("boom")
        Array.fill(shape(0))(Prediction(Array(1.0), 0.0))
      }
      override def fit(batch: TrainingBatch): Unit = ()
      override def save(path: Path): Unit = ()
    }

  describe("InferenceService") {
    it("serves two callers in one predictBatch") {
      val batches = ArrayBuffer.empty[Int]
      val service = new InferenceService(recordingModel(batches, sleepMs = 30), evalBatchSize = 8, parallelGames = 2, coalesceMs = 300)
      try {
        val errors = new ConcurrentLinkedQueue[Throwable]()
        val threads = (0 until 2).map { _ =>
          val t = new Thread(new Runnable {
            def run(): Unit =
              try {
                val _ = service.predict(Array(0f), Array(1, 1, 1, 1))
              } catch { case e: Throwable => val _ = errors.add(e) }
          })
          t.start()
          t
        }
        threads.foreach(_.join(5000))
        assert(errors.isEmpty)
        assert(batches.toList == List(2))
      } finally service.close()
    }

    it("fails both callers when predictBatch throws") {
      val batches = ArrayBuffer.empty[Int]
      val service = new InferenceService(recordingModel(batches, fail = true), evalBatchSize = 8, parallelGames = 2, coalesceMs = 300)
      try {
        val errors = new ConcurrentLinkedQueue[Throwable]()
        val threads = (0 until 2).map { _ =>
          val t = new Thread(new Runnable {
            def run(): Unit =
              try {
                val _ = service.predict(Array(0f), Array(1, 1, 1, 1))
              } catch { case e: Throwable => val _ = errors.add(e) }
          })
          t.start()
          t
        }
        threads.foreach(_.join(5000))
        assert(errors.size == 2)
        errors.forEach { e =>
          assert(e.isInstanceOf[RuntimeException])
          ()
        }
        assert(errors.peek().getMessage == "boom")
      } finally service.close()
    }
  }
}
