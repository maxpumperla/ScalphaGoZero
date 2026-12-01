package org.deeplearning4j.scalphagozero.agents

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.board.GameState
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction, TrainingBatch }
import org.scalatest.funspec.AnyFunSpec

import scala.collection.mutable.ArrayBuffer
import scala.util.Random

class BatchedSearchTest extends AnyFunSpec {

  private val encoder = new ZeroEncoder(5)
  private val moves = encoder.numMoves

  private def uniform: Prediction = Prediction(Array.fill(moves)(1.0 / moves), 0.2)

  describe("ZeroAgent leaf batching") {
    it("calls predict once per created node when evalBatchSize is 1") {
      var calls = 0
      val model = new PolicyValueModel {
        override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
          calls += 1
          uniform
        }
        override def fit(batch: TrainingBatch): Unit = ()
        override def save(path: Path): Unit = ()
      }
      val agent = new ZeroAgent(model, encoder, roundsPerMove = 3, rand = new Random(1), evalBatchSize = 1)
      val state = GameState.newGame(5)
      val move = agent.selectMove(state)
      assert(state.isValidMove(move))
      assert(calls == 4)
    }

    it("submits a batch larger than one when evalBatchSize is 8") {
      val batches = ArrayBuffer.empty[Int]
      val model = new PolicyValueModel {
        override def predict(state: Array[Float], shape: Array[Int]): Prediction = uniform
        override def predictBatch(states: Array[Float], shape: Array[Int]): Array[Prediction] = {
          batches += shape(0)
          Array.fill(shape(0))(uniform)
        }
        override def fit(batch: TrainingBatch): Unit = ()
        override def save(path: Path): Unit = ()
      }
      val agent = new ZeroAgent(model, encoder, roundsPerMove = 8, rand = new Random(2), evalBatchSize = 8)
      val state = GameState.newGame(5)
      val move = agent.selectMove(state)
      assert(state.isValidMove(move))
      assert(batches.exists(_ > 1))
    }

    it("undoes virtual loss when the second batch throws") {
      val batches = ArrayBuffer.empty[Int]
      var during = 0
      var agent: ZeroAgent = null
      val model = new PolicyValueModel {
        override def predict(state: Array[Float], shape: Array[Int]): Prediction = uniform
        override def predictBatch(states: Array[Float], shape: Array[Int]): Array[Prediction] = {
          batches += shape(0)
          if (batches.size == 2) {
            during = agent.searchRoot.totalVisitCount
            throw new RuntimeException("boom")
          }
          Array.fill(shape(0))(uniform)
        }
        override def fit(batch: TrainingBatch): Unit = ()
        override def save(path: Path): Unit = ()
      }
      agent = new ZeroAgent(model, encoder, roundsPerMove = 8, rand = new Random(3), evalBatchSize = 4)
      intercept[RuntimeException] {
        agent.selectMove(GameState.newGame(5))
      }
      val k = batches.head
      assert(agent.searchRoot.totalVisitCount == during - k)
    }
  }
}
