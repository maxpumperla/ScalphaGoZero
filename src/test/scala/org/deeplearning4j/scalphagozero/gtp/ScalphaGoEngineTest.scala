package org.deeplearning4j.scalphagozero.gtp

import org.deeplearning4j.scalphagozero.board.{ BlackPlayer, WhitePlayer }
import org.lisoft.gonector.{ Move, Player }
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

/**
  * Lightweight GTP engine checks. Exact-coordinate goldens live poorly across
  * checkpoint regenerations — prefer [[org.deeplearning4j.scalphagozero.integration.GtpIntegrationTest]]
  * for legality smoke. This suite keeps a single Dual-ResNet load (native memory).
  */
class ScalphaGoEngineTest extends AnyFunSpec {

  private lazy val engine =
    ScalphaGoEngine(numLayers = 2, rnd = new Random(1), roundsPerMove = 10)

  describe("ScalphaGoEngine with shared Storch checkpoint") {
    it("genmove black returns a non-resign move and flips side to play") {
      engine.resizeBoard(5)
      engine.newGame()
      assert(engine.getGameState.nextPlayer == BlackPlayer)
      val mv = engine.nextMove(Player.BLACK)
      assert(mv != null)
      assert(mv != Move.RESIGN)
      assert(engine.getGameState.nextPlayer == WhitePlayer)
    }

    it("genmove white after a few manual stones stays legal") {
      engine.resizeBoard(5)
      engine.newGame()
      assert(engine.addMove(new Move(2, 3), Player.BLACK))
      assert(engine.addMove(new Move(3, 2), Player.WHITE))
      assert(engine.addMove(new Move(3, 3), Player.BLACK))
      val mv = engine.nextMove(Player.WHITE)
      assert(mv != Move.RESIGN)
      assert(engine.getGameState.nextPlayer == BlackPlayer)
    }

    it("alternating genmoves produce a non-empty board without resigning") {
      engine.resizeBoard(5)
      engine.newGame()
      var i = 0
      while (i < 6 && !engine.getGameState.isOver) {
        val player = if (i % 2 == 0) Player.BLACK else Player.WHITE
        val mv = engine.nextMove(player)
        assert(mv != Move.RESIGN, s"resign on ply $i")
        i += 1
      }
      assert(engine.getGameState.lastMove.isDefined)
      if (i == 6 && !engine.getGameState.isOver) {
        assert(engine.getGameState.nextPlayer == BlackPlayer) // 6 plies → black to play
        ()
      }
    }
  }
}
