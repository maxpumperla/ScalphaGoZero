package org.deeplearning4j.scalphagozero.board

import org.deeplearning4j.scalphagozero.board.Move.Play
import org.scalatest.funspec.AnyFunSpec

class GameStateTest extends AnyFunSpec {

  describe("Starting a new 19x19 game") {
    val start = GameState.newGame(19)
    it("should apply moves") {
      val nextState = start.applyMove(Move.Play(Point(16, 16)))

      assert(start == nextState.previousState.get)
      assert(nextState.board.getPlayer(Point(16, 16)).get == BlackPlayer)
      assert(nextState.nextPlayer == WhitePlayer)
    }
  }

  describe("Detect ko in a 5x5 game") {
    var game = GameState.newGame(5)

    it("Apply moves, until ko rule is take the first time") {
      game = game.applyMove(Play(3, 3))
      game = game.applyMove(Play(3, 4))
      game = game.applyMove(Play(4, 4))
      game = game.applyMove(Play(4, 5))
      game = game.applyMove(Play(2, 4))
      game = game.applyMove(Play(2, 5))
      val previous = game
      game = game.applyMove(Play(Point(3, 5))) // initial ko capture
      println("After initial ko: " + game.board)

      assert(previous == game.previousState.get)
      assert(game.board.getPlayer(Point(3, 5)).get == BlackPlayer)
      assert(game.board.getPlayer(Point(3, 4)).isEmpty)
    }

    it("Ko is not allowed to be immediately retaken") {
      println("After initial ko2: " + game.board)
      assert(game.doesMoveViolateKo(WhitePlayer, Play(3, 4)))
    }
  }

  describe("No winner at start of the game") {
    var game = GameState.newGame(5)
    it("should have no winner yet") {
      assert(game.gameResult().isEmpty)
    }

    game = game.applyMove(Play(3, 3))
    game = game.applyMove(Play(3, 4))
    game = game.applyMove(Play(4, 4))
    game = game.applyMove(Play(4, 5))
    it("should have no winner after a few moves played") {
      assert(game.gameResult().isEmpty)
    }
  }

  describe("Won after black player resigns") {
    var game = GameState.newGame(5)
    game = game.applyMove(Play(3, 3)) // black play
    game = game.applyMove(Play(2, 3)) // white play

    it("should be a white win by resignation") {
      game = game.applyMove(Move.Resign)
      val result = game.gameResult().get
      assert(result.winner == WhitePlayer)
      assert(result.toString == "White won by resignation")
    }
  }

  describe("Won after white player resigns") {
    var game = GameState.newGame(5)
    game = game.applyMove(Play(3, 3))
    it("should be a black win") {
      game = game.applyMove(Move.Resign)
      val result = game.gameResult().get
      assert(result.winner == BlackPlayer)
      assert(result.toString == "Black won by resignation")
    }
  }

  describe("Won only after both players pass") {
    var game = GameState.newGame(5)
    game = game.applyMove(Play(3, 3))
    game = game.applyMove(Move.Pass)
    it("should have no winner yet") {
      assert(game.gameResult().isEmpty)
    }

    it("should have winner after the second consecutive pass") {
      game = game.applyMove(Move.Pass)
      // black wins because they have one more stone on the board.
      val result = game.gameResult().get
      assert(result.winner == BlackPlayer)
      assert(result.toString == "Black +24.5")
    }
  }

  describe("isValidMove rejects illegal plays") {
    it("rejects occupied points") {
      var game = GameState.newGame(5)
      game = game.applyMove(Play(3, 3))
      assert(!game.isValidMove(Play(3, 3)))
    }

    it("rejects suicide") {
      // ooo..
      // x.xo.
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 4))
      val game = GameState(board, BlackPlayer)
      assert(!game.isValidMove(Play(1, 2)))
    }

    it("rejects filling a true eye") {
      var board = GoBoard(5)
      // White eye at (5,1): stones at (4,1) and (5,2)
      board = GoRules.placeStone(board, WhitePlayer, Point(4, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(5, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(4, 2))
      val game = GameState(board, WhitePlayer)
      assert(game.doesMoveFillEye(WhitePlayer, Play(5, 1)))
      assert(!game.isValidMove(Play(5, 1)))
    }

    it("allows pass and resign while the game is ongoing") {
      val game = GameState.newGame(5).applyMove(Play(3, 3))
      assert(game.isValidMove(Move.Pass))
      assert(game.isValidMove(Move.Resign))
    }

    it("rejects all moves after the game is over") {
      var game = GameState.newGame(5)
      game = game.applyMove(Move.Pass)
      game = game.applyMove(Move.Pass)
      assert(game.isOver)
      assert(!game.isValidMove(Move.Pass))
      assert(!game.isValidMove(Play(1, 1)))
      assert(!game.isValidMove(Move.Resign))
    }
  }

  describe("Ko legality through isValidMove") {
    it("rejects immediate ko recapture via isValidMove") {
      val game = createKoReadyState()
      // Black just captured at (3,5); white to play cannot retake (3,4)
      assert(game.nextPlayer == WhitePlayer)
      assert(game.doesMoveViolateKo(WhitePlayer, Play(3, 4)))
      assert(!game.isValidMove(Play(3, 4)))
    }

    it("allows ko recapture after an intervening move") {
      var game = createKoReadyState()
      game = game.applyMove(Play(5, 5)) // white plays elsewhere
      game = game.applyMove(Play(1, 1)) // black answers
      assert(game.isValidMove(Play(3, 4))) // white may now retake
    }

    it("allows a simple capture that is not a ko") {
      var game = GameState.newGame(5)
      game = game.applyMove(Play(1, 1))
      game = game.applyMove(Play(1, 2))
      game = game.applyMove(Play(2, 2))
      // white at (2,1) captures black at (1,1) — not a ko situation
      assert(game.isValidMove(Play(2, 1)))
    }
  }

  /** Standard snapback ko setup ending with Black capturing at (3,5). */
  private def createKoReadyState(): GameState = {
    var game = GameState.newGame(5)
    game = game.applyMove(Play(3, 3))
    game = game.applyMove(Play(3, 4))
    game = game.applyMove(Play(4, 4))
    game = game.applyMove(Play(4, 5))
    game = game.applyMove(Play(2, 4))
    game = game.applyMove(Play(2, 5))
    game = game.applyMove(Play(3, 5)) // black ko capture
    game
  }
}
