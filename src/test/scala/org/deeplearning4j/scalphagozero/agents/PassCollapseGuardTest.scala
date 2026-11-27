package org.deeplearning4j.scalphagozero.agents

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.board.{ GameState, Move }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.experience.ZeroExperienceCollector
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction, TrainingBatch }
import org.deeplearning4j.scalphagozero.scoring.GameResult
import org.deeplearning4j.scalphagozero.simulation.ZeroSimulator
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

/**
  * Guards against the empty-board Pass–Pass self-play collapse.
  */
class PassCollapseGuardTest extends AnyFunSpec {

  private val encoder = ZeroEncoder(5)

  /** Stub that puts almost all prior on Pass — would collapse without the ply gate. */
  private def passHungryModel: PolicyValueModel = new PolicyValueModel {
    override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
      val policy = Array.fill(encoder.numMoves)(1e-6)
      policy(encoder.numMoves - 1) = 1.0
      Prediction(policy, 0.0)
    }
    override def fit(batch: TrainingBatch): Unit = ()
    override def save(path: Path): Unit = ()
  }

  describe("recommendedKomi") {
    it("uses half-point komi on small boards") {
      assert(GameResult.recommendedKomi(5) == 0.5f)
      assert(GameResult.recommendedKomi(9) == 0.5f)
    }

    it("keeps standard 6.5 komi on 19×19") {
      assert(GameResult.recommendedKomi(19) == 6.5f)
    }
  }

  describe("self-play early Pass gate") {
    it("forSelfPlay refuses Pass on the empty opening even with Pass-dominant priors") {
      val agent = ZeroAgent.forSelfPlay(passHungryModel, encoder, roundsPerMove = 20, rand = new Random(1))
      assert(agent.minPlyBeforePass == 5)
      val move = agent.selectMove(GameState.newGame(5))
      assert(move != Move.Pass, s"opening move must not be Pass, got $move")
      assert(move.isInstanceOf[Move.Play])
    }

    it("allows Pass once ply reaches minPlyBeforePass") {
      val agent = ZeroAgent.forSelfPlay(passHungryModel, encoder, roundsPerMove = 25, rand = new Random(2))
      var game = GameState.newGame(5)
      // Play enough stones so ply >= 5; Pass becomes eligible.
      val opening = Seq(Play(1, 1), Play(1, 5), Play(5, 1), Play(5, 5), Play(3, 3))
      opening.foreach(m => game = game.applyMove(m))
      assert(ZeroAgent.plyCount(game) == 5)
      val move = agent.selectMove(game)
      assert(move == Move.Pass, s"expected Pass after gate opens with Pass-only prior, got $move")
    }

    it("eval agent may still Pass on empty board (no gate)") {
      val agent = ZeroAgent.forEval(passHungryModel, encoder, roundsPerMove = 20, rand = new Random(3))
      assert(agent.minPlyBeforePass == 0)
      val move = agent.selectMove(GameState.newGame(5))
      assert(move == Move.Pass)
    }
  }

  describe("trivial opening double-Pass experience") {
    it("isOpeningDoublePass detects empty BP-WP") {
      var g = GameState.newGame(5)
      g = g.applyMove(Move.Pass)
      g = g.applyMove(Move.Pass)
      assert(ZeroSimulator.isOpeningDoublePass(g))
    }

    it("does not treat a real game ending in Pass-Pass as opening double-Pass") {
      var g = GameState.newGame(5)
      g = g.applyMove(Play(3, 3))
      g = g.applyMove(Play(3, 4))
      g = g.applyMove(Move.Pass)
      g = g.applyMove(Move.Pass)
      assert(!ZeroSimulator.isOpeningDoublePass(g))
    }

    it("simulateLearningGame skips reward commit for forced opening Pass-Pass") {
      // Agents that always Pass — gate would normally block, so use minPlyBeforePass=0.
      val alwaysPass = new PolicyValueModel {
        override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
          val policy = Array.fill(encoder.numMoves)(0.0)
          policy(encoder.numMoves - 1) = 1.0
          Prediction(policy, 0.0)
        }
        override def fit(batch: TrainingBatch): Unit = ()
        override def save(path: Path): Unit = ()
      }
      val black = new ZeroAgent(alwaysPass, encoder, roundsPerMove = 5, rand = new Random(0), minPlyBeforePass = 0)
      val white = new ZeroAgent(alwaysPass, encoder, roundsPerMove = 5, rand = new Random(1), minPlyBeforePass = 0)
      black.collector = new ZeroExperienceCollector()
      white.collector = new ZeroExperienceCollector()

      ZeroSimulator.simulateLearningGame(black, white, komi = 6.5f, verbose = false)

      assert(black.collector.states.isEmpty, "opening Pass-Pass must not enter black experience")
      assert(white.collector.states.isEmpty, "opening Pass-Pass must not enter white experience")
      assert(black.collector.rewards.isEmpty)
      assert(white.collector.rewards.isEmpty)
    }
  }
}
