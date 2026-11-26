package org.deeplearning4j.scalphagozero.agents

import org.deeplearning4j.nn.graph.ComputationGraph
import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.board._
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

/**
  * Model-free tests of ZeroAgent.selectBranch / UCB scoring.
  * Construction with a null model is fine because selectBranch never touches the network.
  */
class ZeroAgentSelectBranchTest extends AnyFunSpec {

  private val encoder = ZeroEncoder(5)
  private val nullModel: ComputationGraph = null

  private def agent(c: Double = 2.0): ZeroAgent =
    new ZeroAgent(nullModel, encoder, roundsPerMove = 1, c = c, rand = new Random(1))

  private def node(priors: Map[Move, Double], value: Double = 0.0): ZeroTreeNode =
    new ZeroTreeNode(GameState.newGame(5), value, priors, None, None)

  describe("selectBranch") {
    it("returns Pass when there are no valid branches") {
      // Empty board priors that are all invalid (occupied) — use only Resign which is not a play branch.
      // Pass is valid, so include no priors at all:
      val empty = node(Map.empty)
      assert(agent().selectBranch(empty) == Move.Pass)
    }

    it("prefers the higher prior when no visits have been recorded") {
      val n = node(Map(Play(1, 1) -> 0.9, Play(5, 5) -> 0.1))
      assert(agent().selectBranch(n) == Play(1, 1))
    }

    it("prefers a move with higher Q after visits") {
      val n = node(Map(Play(1, 1) -> 0.5, Play(5, 5) -> 0.5))
      // With c=0, score = q only
      n.recordVisit(Play(1, 1), 0.1)
      n.recordVisit(Play(5, 5), 0.9)
      assert(agent(c = 0.0).selectBranch(n) == Play(5, 5))
    }

    it("exploration term favors unvisited moves when c is large") {
      val n = node(Map(Play(1, 1) -> 0.5, Play(5, 5) -> 0.5))
      // Heavily visit (1,1) with mediocre value; leave (5,5) unvisited
      for (_ <- 1 to 20) n.recordVisit(Play(1, 1), 0.2)
      val chosen = agent(c = 5.0).selectBranch(n)
      assert(chosen == Play(5, 5))
    }
  }
}
