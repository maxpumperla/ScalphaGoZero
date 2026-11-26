package org.deeplearning4j.scalphagozero.integration

import org.deeplearning4j.scalphagozero.board.{ BlackPlayer, Move => BoardMove, WhitePlayer }
import org.deeplearning4j.scalphagozero.gtp.ScalphaGoEngine
import org.lisoft.gonector.{ Move, Player }
import org.scalatest.funspec.AnyFunSpec

import scala.util.Random

/**
  * Phase 2: GTP smoke focused on legality, not brittle exact coordinates.
  */
class GtpIntegrationTest extends AnyFunSpec {

  private def engine(): ScalphaGoEngine =
    ScalphaGoEngine(numLayers = 2, rnd = new Random(1), roundsPerMove = 10)

  describe("GTP genmove legality smoke") {
    it("resizeBoard accepts 5 and rejects out-of-range sizes") {
      val e = engine()
      assert(e.resizeBoard(5))
      assert(!e.resizeBoard(2))
      assert(!e.resizeBoard(25))
    }

    it("genmove returns a move that is applied to internal state") {
      val e = engine()
      e.resizeBoard(5)
      val before = e.getGameState
      assert(before.nextPlayer == BlackPlayer)
      val mv = e.nextMove(Player.BLACK)
      assert(mv != null)
      val after = e.getGameState
      assert(after != before)
      assert(after.nextPlayer == WhitePlayer)
    }

    it("alternating genmoves stay on legal board states for several plies") {
      val e = engine()
      e.resizeBoard(5)
      var resignCount = 0
      for (i <- 0 until 8) {
        val player = if (i % 2 == 0) Player.BLACK else Player.WHITE
        val expectedColor = if (i % 2 == 0) BlackPlayer else WhitePlayer
        assert(e.getGameState.nextPlayer == expectedColor)
        val mv = e.nextMove(player)
        if (mv == Move.RESIGN) resignCount += 1
        // Engine resigns when addMove fails (illegal selection) — treat that as a bug signal.
      }
      assert(resignCount == 0, s"engine resigned $resignCount times (likely illegal genmove)")
      assert(!e.getGameState.isOver || e.getGameState.lastMove.exists(m => m == BoardMove.Pass || m == BoardMove.Resign))
    }

    it("addMove rejects wrong-color plays") {
      val e = engine()
      e.resizeBoard(5)
      assert(!e.addMove(new Move(0, 0), Player.WHITE)) // black to play
      assert(e.addMove(new Move(2, 2), Player.BLACK))
      assert(!e.addMove(new Move(1, 1), Player.BLACK)) // white to play
    }

    it("reports identity metadata") {
      val e = engine()
      assert(e.getName == "ScalphaGoZero")
      assert(e.getVersion.nonEmpty)
      assert(!e.canScore)
    }
  }
}
