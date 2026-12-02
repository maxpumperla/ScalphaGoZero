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
  * Guards against Pass–Pass collapse and premature Pass in eval/human play.
  */
class PassCollapseGuardTest extends AnyFunSpec {

  private val encoder = ZeroEncoder(5)

  /** Stub that puts almost all prior on Pass. */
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

  describe("eval Pass discipline (passOnlyIfNoLegalPlay)") {
    it("selectableMoves drops Pass whenever any Play is present") {
      val agent = ZeroAgent.forEval(passHungryModel, encoder, roundsPerMove = 1, rand = new Random(1))
      assert(agent.passOnlyIfNoLegalPlay)
      val got = agent.selectableMoves(GameState.newGame(5), Seq(Play(2, 2), Move.Pass, Play(3, 3)))
      assert(got == Seq(Play(2, 2), Play(3, 3)))
      assert(!got.contains(Move.Pass))
    }

    it("selectableMoves keeps Pass when it is the only move") {
      val agent = ZeroAgent.forEval(passHungryModel, encoder, roundsPerMove = 1, rand = new Random(1))
      assert(agent.selectableMoves(GameState.newGame(5), Seq(Move.Pass)) == Seq(Move.Pass))
    }

    it("forEval refuses Pass mid-game when stone plays remain (pass-hungry net)") {
      val agent = ZeroAgent.forEval(passHungryModel, encoder, roundsPerMove = 25, rand = new Random(2))
      var game = GameState.newGame(5)
      Seq(Play(1, 1), Play(1, 5), Play(5, 1), Play(5, 5), Play(3, 3)).foreach(m => game = game.applyMove(m))
      val move = agent.selectMove(game)
      assert(move != Move.Pass, s"must play a stone while legal plays exist, got $move")
      assert(move.isInstanceOf[Move.Play])
    }

    it("forEval still refuses Pass deep into a longer mid-game") {
      val agent = ZeroAgent.forEval(passHungryModel, encoder, roundsPerMove = 25, rand = new Random(3))
      var game = GameState.newGame(5)
      val longer = Seq(
        Play(1, 1), Play(1, 5), Play(5, 1), Play(5, 5), Play(3, 3),
        Play(3, 2), Play(2, 3), Play(4, 3), Play(3, 4), Play(2, 2),
        Play(4, 4), Play(2, 4)
      )
      longer.foreach(m => if (!game.isOver && game.isValidMove(m)) game = game.applyMove(m))
      assert(ZeroAgent.plyCount(game) >= 10, s"expected a deep mid-game, ply=${ZeroAgent.plyCount(game)}")
      assert(!game.isOver)
      val move = agent.selectMove(game)
      assert(move != Move.Pass, s"must play a stone while legal plays exist at ply ${ZeroAgent.plyCount(game)}, got $move")
      assert(move.isInstanceOf[Move.Play])
    }
  }

  describe("self-play ply gate") {
    it("forSelfPlay refuses Pass on the empty opening even with Pass-dominant priors") {
      val agent = ZeroAgent.forSelfPlay(passHungryModel, encoder, roundsPerMove = 20, rand = new Random(1))
      assert(!agent.passOnlyIfNoLegalPlay)
      assert(agent.minPlyBeforePass == 12) // max(5, 25/2)
      val move = agent.selectMove(GameState.newGame(5))
      assert(move != Move.Pass, s"opening move must not be Pass, got $move")
      assert(move.isInstanceOf[Move.Play])
    }

    it("forSelfPlay may Pass after minPlyBeforePass with Pass-dominant prior") {
      val agent = ZeroAgent.forSelfPlay(passHungryModel, encoder, roundsPerMove = 25, rand = new Random(2))
      var game = GameState.newGame(5)
      // 12 plies so Pass becomes eligible under the self-play gate
      val cycle = Seq(Play(1, 1), Play(1, 5), Play(5, 1), Play(5, 5), Play(3, 3), Play(3, 2), Play(2, 3), Play(4, 3),
        Play(3, 4), Play(2, 2), Play(4, 4), Play(2, 4))
      cycle.foreach(m => if (!game.isOver && game.isValidMove(m)) game = game.applyMove(m))
      assert(ZeroAgent.plyCount(game) >= agent.minPlyBeforePass || game.isOver)
      if (!game.isOver) {
        val move = agent.selectMove(game)
        assert(move == Move.Pass, s"expected Pass after gate with Pass-only prior, got $move")
        ()
      }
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
      val alwaysPass = new PolicyValueModel {
        override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
          val policy = Array.fill(encoder.numMoves)(0.0)
          policy(encoder.numMoves - 1) = 1.0
          Prediction(policy, 0.0)
        }
        override def fit(batch: TrainingBatch): Unit = ()
        override def save(path: Path): Unit = ()
      }
      val black =
        new ZeroAgent(
          alwaysPass,
          encoder,
          roundsPerMove = 5,
          rand = new Random(0),
          passOnlyIfNoLegalPlay = false,
          minPlyBeforePass = 0
        )
      val white =
        new ZeroAgent(
          alwaysPass,
          encoder,
          roundsPerMove = 5,
          rand = new Random(1),
          passOnlyIfNoLegalPlay = false,
          minPlyBeforePass = 0
        )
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
