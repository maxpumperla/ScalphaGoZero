package org.deeplearning4j.scalphagozero.agents

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.board._
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction, TrainingBatch }
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

/**
  * Model-free tests of ZeroAgent.selectBranch / UCB scoring.
  * Dummy model is fine because selectBranch never touches the network.
  */
class ZeroAgentSelectBranchTest extends AnyFunSpec {

  private val encoder = ZeroEncoder(5)
  private val dummyModel: PolicyValueModel = new PolicyValueModel {
    override def predict(state: Array[Float], shape: Array[Int]): Prediction =
      Prediction(Array.fill(encoder.numMoves)(0.0), 0.0)
    override def fit(batch: TrainingBatch): Unit = ()
    override def save(path: Path): Unit = ()
  }

  private def agent(c: Double = 2.0, rand: Random = new Random(1)): ZeroAgent =
    new ZeroAgent(dummyModel, encoder, roundsPerMove = 1, c = c, rand = rand)

  private def node(priors: Map[Move, Double], value: Double = 0.0): ZeroTreeNode =
    new ZeroTreeNode(GameState.newGame(5), value, priors, None, None)

  describe("selectBranch") {
    it("returns Pass when there are no valid branches") {
      val empty = node(Map.empty)
      assert(agent().selectBranch(empty) == Move.Pass)
    }

    it("prefers the higher prior when no visits have been recorded") {
      val n = node(Map(Play(1, 1) -> 0.9, Play(5, 5) -> 0.1))
      assert(agent().selectBranch(n) == Play(1, 1))
    }

    it("prefers a move with higher Q after visits") {
      val n = node(Map(Play(1, 1) -> 0.5, Play(5, 5) -> 0.5))
      n.recordVisit(Play(1, 1), 0.1)
      n.recordVisit(Play(5, 5), 0.9)
      assert(agent(c = 0.0).selectBranch(n) == Play(5, 5))
    }

    it("exploration term favors unvisited moves when c is large") {
      val n = node(Map(Play(1, 1) -> 0.5, Play(5, 5) -> 0.5))
      for (_ <- 1 to 20) n.recordVisit(Play(1, 1), 0.2)
      val chosen = agent(c = 5.0).selectBranch(n)
      assert(chosen == Play(5, 5))
    }

    it("argMaxRandomTies samples uniformly among equal scores") {
      // Use one advancing RNG: java.util.Random's first nextInt(2) is 1 for many small seeds.
      val items = Seq(Play(1, 1), Play(5, 5))
      val a = agent(rand = new Random(12345))
      val counts = scala.collection.mutable.Map[Move, Int]().withDefaultValue(0)
      for (_ <- 0 until 200) {
        counts(a.argMaxRandomTies(items, (_: Move) => 1.0)) += 1
      }
      assert(counts(Play(1, 1)) > 40, s"expected many low-index picks, got $counts")
      assert(counts(Play(5, 5)) > 40, s"expected many high-index picks, got $counts")
    }

    it("breaks equal PUCT ties without favoring higher encodeMove indices") {
      // Play(1,1) encode=0, Play(5,5) encode=24 — old maxBy(_, encode) always picked (5,5).
      val n = node(Map(Play(1, 1) -> 0.5, Play(5, 5) -> 0.5))
      val a = agent(rand = new Random(12345))
      val counts = scala.collection.mutable.Map[Move, Int]().withDefaultValue(0)
      for (_ <- 0 until 200) {
        counts(a.selectBranch(n)) += 1
      }
      assert(counts(Play(1, 1)) > 40, s"expected many low-index picks, got $counts")
      assert(counts(Play(5, 5)) > 40, s"expected many high-index picks, got $counts")
    }
  }
}
