package org.deeplearning4j.scalphagozero.agents

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.board.{ GameState, Move }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction, TrainingBatch }
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

/**
  * Temperature cut-off and fresh-root-per-move (no tree reuse) for ZeroAgent.
  */
class ZeroAgentTemperatureTest extends AnyFunSpec {

  private val encoder = ZeroEncoder(5)

  private val stubModel: PolicyValueModel = new PolicyValueModel {
    override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
      val policy = Array.fill(encoder.numMoves)(1.0 / encoder.numMoves)
      Prediction(policy, 0.0)
    }
    override def fit(batch: TrainingBatch): Unit = ()
    override def save(path: Path): Unit = ()
  }

  private def nodeWithVisits(visits: Map[Move, Int]): ZeroTreeNode = {
    val priors = visits.keys.map(m => m -> 0.5).toMap
    val n = new ZeroTreeNode(GameState.newGame(5), 0.0, priors, None, None)
    visits.foreach { case (m, count) =>
      for (_ <- 0 until count) n.recordVisit(m, 0.1)
    }
    n
  }

  describe("temperature cut-off") {
    it("samples from visit weights when ply is below temperatureMoves") {
      val a = new ZeroAgent(
        stubModel,
        encoder,
        roundsPerMove = 1,
        rand = new Random(0),
        temperatureMoves = 2,
        temperature = 1.0
      )
      val root = nodeWithVisits(Map(Play(1, 1) -> 1, Play(5, 5) -> 100))
      val moves = Seq(Play(1, 1), Play(5, 5))
      // Fixed seed 0 with weights [1,100] picks the rare branch for the first draw.
      val weights = Array(1.0, 100.0)
      val expectedIdx = ProbabilityDistribution(weights, new Random(0)).selectRandomIdx()
      val got = a.selectValidNextMove(moves, root, ply = 0)
      assert(got == moves(expectedIdx))
    }

    it("returns argmax visits once ply reaches temperatureMoves") {
      val a = new ZeroAgent(
        stubModel,
        encoder,
        roundsPerMove = 1,
        rand = new Random(0),
        temperatureMoves = 2,
        temperature = 1.0
      )
      val root = nodeWithVisits(Map(Play(1, 1) -> 1, Play(5, 5) -> 100))
      val moves = Seq(Play(1, 1), Play(5, 5))
      assert(a.selectValidNextMove(moves, root, ply = 2) == Play(5, 5))
      assert(a.selectValidNextMove(moves, root, ply = 10) == Play(5, 5))
    }
  }

  describe("fresh root per move (no tree reuse)") {
    it("searchRoot matches the state passed into the latest selectMove") {
      val agent = new ZeroAgent(stubModel, encoder, roundsPerMove = 3, rand = new Random(1), useMcPlayout = false)
      val g0 = GameState.newGame(5)
      val _ = agent.selectMove(g0)
      assert(agent.searchRoot.gameState == g0)

      val g1 = g0.applyMove(Play(3, 3))
      val _ = agent.selectMove(g1)
      assert(agent.searchRoot.gameState == g1)
      assert(agent.searchRoot.parent.isEmpty)
    }
  }
}
