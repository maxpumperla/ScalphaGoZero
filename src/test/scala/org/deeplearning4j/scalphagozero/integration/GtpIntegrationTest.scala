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

  // One engine for the suite — repeated Dual-ResNet loads exhaust JavaCPP native memory.
  private lazy val shared: ScalphaGoEngine =
    ScalphaGoEngine(numLayers = 2, rnd = new Random(1), roundsPerMove = 10)

  describe("GTP genmove legality smoke") {
    it("resizeBoard accepts 5 and rejects out-of-range sizes") {
      assert(shared.resizeBoard(5))
      assert(!shared.resizeBoard(2))
      assert(!shared.resizeBoard(25))
    }

    it("genmove returns a move that is applied to internal state") {
      shared.resizeBoard(5)
      shared.newGame()
      val before = shared.getGameState
      assert(before.nextPlayer == BlackPlayer)
      val mv = shared.nextMove(Player.BLACK)
      assert(mv != null)
      val after = shared.getGameState
      assert(after != before)
      assert(after.nextPlayer == WhitePlayer)
    }

    it("alternating genmoves stay on legal board states for several plies") {
      shared.resizeBoard(5)
      shared.newGame()
      var resignCount = 0
      var i = 0
      // Stop at natural game end (double pass); post-game genmove→RESIGN is not a legality bug.
      while (i < 8 && !shared.getGameState.isOver) {
        val player = if (i % 2 == 0) Player.BLACK else Player.WHITE
        val expectedColor = if (i % 2 == 0) BlackPlayer else WhitePlayer
        assert(shared.getGameState.nextPlayer == expectedColor)
        val mv = shared.nextMove(player)
        if (mv == Move.RESIGN) resignCount += 1
        i += 1
      }
      assert(resignCount == 0, s"engine resigned $resignCount times (likely illegal genmove)")
      assert(
        !shared.getGameState.isOver || shared.getGameState.lastMove.exists(m =>
          m == BoardMove.Pass || m == BoardMove.Resign
        )
      )
    }

    it("addMove rejects wrong-color plays") {
      shared.resizeBoard(5)
      shared.newGame()
      assert(!shared.addMove(new Move(0, 0), Player.WHITE)) // black to play
      assert(shared.addMove(new Move(2, 2), Player.BLACK))
      assert(!shared.addMove(new Move(1, 1), Player.BLACK)) // white to play
    }

    it("addMove rejects illegal board plays without mutating state") {
      shared.resizeBoard(5)
      shared.newGame()
      assert(shared.addMove(new Move(2, 2), Player.BLACK))
      val afterBlack = shared.getGameState
      // Occupied point — must not apply
      assert(!shared.addMove(new Move(2, 2), Player.WHITE))
      assert(shared.getGameState eq afterBlack)
    }

    // #41: wrong-color genmove must not look like a clean resignation
    it("nextMove with wrong color falls back to Pass for the side to play") {
      shared.resizeBoard(5)
      shared.newGame()
      assert(shared.getGameState.nextPlayer == BlackPlayer)
      val mv = shared.nextMove(Player.WHITE) // out of sync with side to play
      assert(mv == Move.PASS, s"expected Pass fallback, got $mv")
      assert(shared.getGameState.nextPlayer == WhitePlayer) // Pass applied for Black
      assert(shared.getGameState.lastMove.contains(BoardMove.Pass))
    }

    it("reports identity metadata") {
      assert(shared.getName == "ScalphaGoZero")
      assert(shared.getVersion.nonEmpty)
      assert(!shared.canScore)
    }

    it("boardsize mid-session resets to a fresh empty board") {
      shared.resizeBoard(5)
      shared.newGame()
      assert(shared.addMove(new Move(2, 2), Player.BLACK))
      assert(shared.getGameState.board.getPlayer(
          org.deeplearning4j.scalphagozero.board.Point(3, 3)
        ).isDefined)
      assert(shared.resizeBoard(5))
      val after = shared.getGameState
      assert(!after.isOver)
      assert(after.nextPlayer == BlackPlayer)
      assert(after.board.getPlayer(org.deeplearning4j.scalphagozero.board.Point(3, 3)).isEmpty)
      val mv = shared.nextMove(Player.BLACK)
      assert(mv != null)
      assert(mv != Move.RESIGN)
    }

    it("genmove after double Pass returns RESIGN") {
      shared.resizeBoard(5)
      shared.newGame()
      assert(shared.addMove(Move.PASS, Player.BLACK))
      assert(shared.addMove(Move.PASS, Player.WHITE))
      assert(shared.getGameState.isOver)
      val before = shared.getGameState
      val mv = shared.nextMove(Player.BLACK)
      assert(mv == Move.RESIGN)
      assert(shared.getGameState eq before)
    }
  }
}
