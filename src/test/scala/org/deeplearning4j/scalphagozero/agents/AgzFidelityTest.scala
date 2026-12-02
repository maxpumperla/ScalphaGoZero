package org.deeplearning4j.scalphagozero.agents

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.board.{ GameState, Move }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, PolicyValueModels, Prediction, TrainingBatch, MlBackend }
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

class AgzFidelityTest extends AnyFunSpec {

  private val encoder = ZeroEncoder(5)

  describe("Dirichlet root noise") {
    it("mixes and renormalizes branch priors to sum ~1") {
      val priors = Map(Play(1, 1) -> 0.7, Play(2, 2) -> 0.2, Play(3, 3) -> 0.1, Move.Pass -> 0.0)
      val node = new ZeroTreeNode(GameState.newGame(5), 0.0, priors, None, None)
      val before = node.moves.map(node.prior).sum
      assert(math.abs(before - 1.0) < 1e-9 || before > 0.0)
      node.applyDirichletNoise(0.25, 0.3, new Random(42))
      val after = node.moves.map(node.prior).sum
      assert(math.abs(after - 1.0) < 1e-9)
      assert(node.moves.forall(m => node.prior(m) > 0.0))
    }

    it("same seed yields identical mixed priors") {
      val priors = Map(Play(1, 1) -> 0.7, Play(2, 2) -> 0.2, Play(3, 3) -> 0.1, Move.Pass -> 0.0)
      val a = new ZeroTreeNode(GameState.newGame(5), 0.0, priors, None, None)
      val b = new ZeroTreeNode(GameState.newGame(5), 0.0, priors, None, None)
      a.applyDirichletNoise(0.25, 0.3, new Random(42))
      b.applyDirichletNoise(0.25, 0.3, new Random(42))
      assert(a.moves == b.moves)
      a.moves.foreach(m => assert(math.abs(a.prior(m) - b.prior(m)) < 1e-12, s"prior mismatch at $m"))
    }

    it("epsilon 0 leaves priors unchanged") {
      val priors = Map(Play(1, 1) -> 0.7, Play(2, 2) -> 0.2, Play(3, 3) -> 0.1, Move.Pass -> 0.0)
      val node = new ZeroTreeNode(GameState.newGame(5), 0.0, priors, None, None)
      val before = node.moves.map(m => m -> node.prior(m)).toMap
      node.applyDirichletNoise(0.0, 0.3, new Random(42))
      node.moves.foreach(m => assert(node.prior(m) == before(m)))
    }

    it("sample produces a valid probability vector") {
      val d = Dirichlet.sample(0.3, 8, new Random(7))
      assert(d.length == 8)
      assert(math.abs(d.sum - 1.0) < 1e-9)
      assert(d.forall(_ >= 0.0))
    }
  }

  describe("Value head scale") {
    it("predict returns value in [-1, 1]") {
      val m = PolicyValueModels.create(MlBackend.Storch, blocks = 1, planes = 11, boardSize = 5)
      val pred = m.predict(Array.fill(1 * 11 * 5 * 5)(0f), Array(1, 11, 5, 5))
      assert(pred.value >= -1.0 && pred.value <= 1.0)
      assert(!pred.value.isNaN)
    }
  }

  describe("plyCount and temperature selection helpers") {
    it("plyCount is 0 at root and increments with moves") {
      var g = GameState.newGame(5)
      assert(ZeroAgent.plyCount(g) == 0)
      g = g.applyMove(Play(3, 3))
      assert(ZeroAgent.plyCount(g) == 1)
      g = g.applyMove(Play(3, 4))
      assert(ZeroAgent.plyCount(g) == 2)
    }
  }

  describe("Leaf path without MC") {
    it("selectMove completes with useMcPlayout=false using a stub value model") {
      val stub = new PolicyValueModel {
        override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
          val policy = Array.fill(encoder.numMoves)(1.0 / encoder.numMoves)
          Prediction(policy, 0.1)
        }
        override def fit(batch: TrainingBatch): Unit = ()
        override def save(path: Path): Unit = ()
      }
      val agent = new ZeroAgent(stub, encoder, roundsPerMove = 5, rand = new Random(1), useMcPlayout = false)
      val move = agent.selectMove(GameState.newGame(5))
      assert(move != Move.Resign)
    }
  }

  describe("Pass in visit selection") {
    it("prefers a stone play over Pass when both are legal (even with Pass-dominant prior)") {
      val stub = new PolicyValueModel {
        override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
          val policy = Array.fill(encoder.numMoves)(0.0)
          policy(encoder.numMoves - 1) = 1.0 // Pass
          Prediction(policy, 0.0)
        }
        override def fit(batch: TrainingBatch): Unit = ()
        override def save(path: Path): Unit = ()
      }
      val agent = new ZeroAgent(stub, encoder, roundsPerMove = 30, rand = new Random(0), useMcPlayout = false)
      val move = agent.selectMove(GameState.newGame(5))
      assert(move.isInstanceOf[Move.Play], s"expected a stone play, got $move")
    }
  }
}
