package org.deeplearning4j.scalphagozero.board

import org.scalatest.funspec.AnyFunSpec

class GoRulesTest extends AnyFunSpec {

  describe("Capturing a stone on a new 19x19 Board") {
    var board = GoBoard(9)

    it("should place and confirm a black stone") {
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 2))
      assert(board.getPlayer(Point(2, 2)).contains(BlackPlayer))
    }
    it("if black's liberties go down to two, the stone should still be there") {
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      assert(board.getPlayer(Point(2, 2)).contains(BlackPlayer))
    }
    it("if black's liberties go down to one, the stone should still be there") {
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 3))
      assert(board.getPlayer(Point(2, 2)).contains(BlackPlayer))
    }
    it("finally, if all liberties are taken, the stone should be gone") {
      board = GoRules.placeStone(board, WhitePlayer, Point(3, 2))
      assert(board.getPlayer(Point(2, 2)).isEmpty)
    }
  }

  describe("Capturing two stones on a new 19x19 Board") {
    var board = GoBoard(9)

    it("should place and confirm two black stones") {
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 3))

      assert(board.getPlayer(Point(2, 2)).contains(BlackPlayer))
      assert(board.getPlayer(Point(2, 3)).contains(BlackPlayer))
    }
    it("if black's liberties go down to two, the stone should still be there") {
      board = GoRules.placeStone(board, WhitePlayer, Point(3, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(3, 3))
      assert(board.getPlayer(Point(2, 2)).contains(BlackPlayer))
      assert(board.getPlayer(Point(2, 3)).contains(BlackPlayer))
    }
    it("finally, if all liberties are taken, the stone should be gone") {
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 4))
      //println(board)
      assert(board.getPlayer(Point(2, 2)).isEmpty)
      assert(board.getPlayer(Point(2, 3)).isEmpty)
    }
  }

  describe("If you capture a stone, it's not suicide") {
    var board = GoBoard(9)
    it("should regain liberties by capturing") {
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 2))
      assert(board.getPlayer(Point(1, 1)).isEmpty)
      assert(board.getPlayer(Point(2, 1)).contains(WhitePlayer))
      assert(board.getPlayer(Point(1, 2)).contains(WhitePlayer))
    }
  }

  describe("Filling your own eye is prohibited") {
    val board = createBoardWithEyes()
    it("Filling non-eye allowed") {
      assert(!GoRules.doesMoveFillEye(board, WhitePlayer, Point(2, 1)))
      assert(!GoRules.doesMoveFillEye(board, WhitePlayer, Point(1, 1)))
      assert(!GoRules.doesMoveFillEye(board, WhitePlayer, Point(1, 5)))
      assert(!GoRules.doesMoveFillEye(board, WhitePlayer, Point(2, 4)))
      assert(!GoRules.doesMoveFillEye(board, BlackPlayer, Point(2, 1)))
      assert(!GoRules.doesMoveFillEye(board, BlackPlayer, Point(5, 1)))
      assert(!GoRules.doesMoveFillEye(board, WhitePlayer, Point(5, 5)))
    }
    it("Filling eye not allowed") {

      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(5, 1)))
      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(3, 3)))
    }
  }

  /** #39: ortho-insufficient positions must return false (early-exit) without being eyes. */
  describe("doesMoveFillEye early-exit when orthogonal neighbors are insufficient") {
    it("empty board: corner, edge, and center are not eyes") {
      val empty = GoBoard(5)
      assert(!GoRules.doesMoveFillEye(empty, BlackPlayer, Point(1, 1))) // corner
      assert(!GoRules.doesMoveFillEye(empty, BlackPlayer, Point(1, 3))) // edge
      assert(!GoRules.doesMoveFillEye(empty, BlackPlayer, Point(3, 3))) // center
    }
    it("true eyes on the fixture board still detect as filling") {
      val board = createBoardWithEyes()
      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(5, 1)))
      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(3, 3)))
    }
  }

  /**
    * Sometimes it's hard to tell if its one of the 2 remaining eyes
    */
  describe("Filling your own eye is should be prohibited in these edge cases") {
    val board = createBoardWithEdgeCaseEyes()
    println(board)
    it("Filling non-eye allowed") {
      assert(!GoRules.doesMoveFillEye(board, BlackPlayer, Point(2, 2)))
      assert(!GoRules.doesMoveFillEye(board, WhitePlayer, Point(7, 3)))
      assert(!GoRules.doesMoveFillEye(board, BlackPlayer, Point(1, 1)))
    }
    it("Filling eye not allowed") {
      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(4, 6)))
      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(8, 2)))
      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(9, 1)))
      assert(GoRules.doesMoveFillEye(board, BlackPlayer, Point(7, 9)))
      assert(GoRules.doesMoveFillEye(board, BlackPlayer, Point(6, 8)))
      assert(GoRules.doesMoveFillEye(board, WhitePlayer, Point(3, 5)))
    }
  }

  /**
    * 1 .....
    * 2 .oo.o
    * 3 xo.o.
    * 4 ooooo
    * 5 .o...
    */
  def createBoardWithEyes(): GoBoard = {
    var board = GoBoard(5)
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 1))
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 2))
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 3))
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 4))
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 5))
    board = GoRules.placeStone(board, WhitePlayer, Point(5, 2))
    board = GoRules.placeStone(board, WhitePlayer, Point(3, 2))
    board = GoRules.placeStone(board, WhitePlayer, Point(3, 4))
    board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
    board = GoRules.placeStone(board, WhitePlayer, Point(2, 3))
    board = GoRules.placeStone(board, WhitePlayer, Point(2, 5))
    board = GoRules.placeStone(board, BlackPlayer, Point(3, 1))
    board
  }

  /**
    * There are eyes in this board that may be hard to recognize using a strict approach.
    * 1 .X.......  // no eye
    * 2 X.X.OO...  // no eyes
    * 3 ...O.OO..  // white eye 3,5
    * 4 ...OO.O..  // white eye 4,6
    * 5 ....OOXXX
    * 6 ......X.X  // black eye 6,8
    * 7 OO.....X.  // black eye 6,9
    * 8 O.O....XX  // white eye 8,2
    * 9 .OO......  // white eye 9,1
    */
  def createBoardWithEdgeCaseEyes(): GoBoard = {
    var board = GoBoard(9)
    board = GoRules.placeStone(board, BlackPlayer, Point(1, 2))
    board = GoRules.placeStone(board, BlackPlayer, Point(2, 1))
    board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
    board = GoRules.placeStone(board, WhitePlayer, Point(2, 5))
    board = GoRules.placeStone(board, WhitePlayer, Point(2, 6))
    board = GoRules.placeStone(board, WhitePlayer, Point(3, 4))
    board = GoRules.placeStone(board, WhitePlayer, Point(3, 6))
    board = GoRules.placeStone(board, WhitePlayer, Point(3, 7))
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 4))
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 5))
    board = GoRules.placeStone(board, WhitePlayer, Point(4, 7))
    board = GoRules.placeStone(board, WhitePlayer, Point(5, 5))
    board = GoRules.placeStone(board, WhitePlayer, Point(5, 6))
    board = GoRules.placeStone(board, BlackPlayer, Point(5, 7))
    board = GoRules.placeStone(board, BlackPlayer, Point(5, 8))
    board = GoRules.placeStone(board, BlackPlayer, Point(5, 9))
    board = GoRules.placeStone(board, BlackPlayer, Point(6, 7))
    board = GoRules.placeStone(board, BlackPlayer, Point(6, 9))
    board = GoRules.placeStone(board, WhitePlayer, Point(7, 1))
    board = GoRules.placeStone(board, WhitePlayer, Point(7, 2))
    board = GoRules.placeStone(board, BlackPlayer, Point(7, 8))
    board = GoRules.placeStone(board, WhitePlayer, Point(8, 1))
    board = GoRules.placeStone(board, WhitePlayer, Point(8, 3))
    board = GoRules.placeStone(board, BlackPlayer, Point(8, 8))
    board = GoRules.placeStone(board, BlackPlayer, Point(8, 9))
    board = GoRules.placeStone(board, WhitePlayer, Point(9, 2))
    board = GoRules.placeStone(board, WhitePlayer, Point(9, 3))
    board
  }

  describe("Test removing liberties:") {
    it("a stone with four liberties should end up with three if an opponent stone is added") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      val whiteString = board.getGoString(Point(2, 2)).get
      assert(whiteString.numLiberties == 4)

      board = GoRules.placeStone(board, BlackPlayer, Point(3, 2))
      //val newWhiteString = board.getGoString(Point(2, 2)).get
      //assert(whiteString.numLiberties == 3)
    }
  }

  describe("Empty triangle test:") {
    it("an empty triangle in the corner with one white stone should have 3 liberties") {
      // x x
      // x o
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))

      val blackString: GoString = board.getGoString(Point(1, 1)).get

      assert(blackString.numLiberties == 3)
      assert(blackString.liberties.contains(Point(3, 2)))
      assert(blackString.liberties.contains(Point(2, 3)))
      assert(blackString.liberties.contains(Point(1, 3)))
      //println(board)
    }
  }

  describe("Test self capture:") {
    // ooo..
    // x.xo.
    it("black can't take it's own last liberty") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 4))
      //println(board)
      assert(GoRules.isSelfCapture(board, BlackPlayer, Point(1, 2)))
    }

    // o.o..
    // x.xo.
    it("but if we remove one white stone, the move becomes legal") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 4))
      //println(board)
      assert(!GoRules.isSelfCapture(board, BlackPlayer, Point(1, 2)))
    }

    // xx...
    // oox..
    // x.o..
    it("if we capture a stone in the process, it's not self-atari") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 3))
      //println(board)
      assert(!GoRules.isSelfCapture(board, BlackPlayer, Point(1, 2)))
    }

    // xx...
    // o.x..
    // xxx..
    it("Should not be able refill eye after capture") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 3))
      //println(board)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 2)) // captures 2 stones
      assert(board.getPlayer(Point(1, 2)).contains(BlackPlayer))
      //println("just played Black at 1, 2 (capturing 2 white stones)\n" + board)
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1)) // refill first of 2 spaces in eye
      //println("just played White at 2, 1\n" + board)
      assert(board.getPlayer(Point(1, 2)).contains(BlackPlayer))

      assert(GoRules.isSelfCapture(board, WhitePlayer, Point(2, 2)))
    }

    // xx...
    // o.x..
    // xxo..
    it("OK to refill eye after capture if doing so captures opponent stones") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 3))
      //println(board)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 2)) // captures 2 stones
      assert(board.getPlayer(Point(1, 2)).contains(BlackPlayer))
      //println("just played Black at 1, 2 (capturing 2 white stones)\n" + board)
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1)) // refill first of 2 spaces in eye
      //println("just played White at 2, 1\n" + board)
      assert(board.getPlayer(Point(1, 2)).contains(BlackPlayer))

      //println("White playing at 2,2 is OK because it captures 2 plack stones in doing so")
      assert(!GoRules.isSelfCapture(board, WhitePlayer, Point(2, 2)))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      //println("just played White at 2, 2\n" + board)
    }
  }

  describe("Capture counters and willCapture") {
    it("increments blackCaptures when black takes a stone") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 2))
      assert(board.blackCaptures == 0)
      assert(GoRules.willCapture(board, BlackPlayer, Point(2, 1)))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 1))
      assert(board.getPlayer(Point(1, 1)).isEmpty)
      assert(board.blackCaptures == 1)
      assert(board.whiteCaptures == 0)
    }

    it("increments whiteCaptures when white takes a stone") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 2))
      assert(GoRules.willCapture(board, WhitePlayer, Point(2, 1)))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 1))
      assert(board.whiteCaptures == 1)
      assert(board.blackCaptures == 0)
    }

    it("increments captures by captured string size") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 3))
      assert(board.getPlayer(Point(1, 1)).isEmpty)
      assert(board.getPlayer(Point(1, 2)).isEmpty)
      assert(board.blackCaptures == 2)
    }

    it("placeStone on occupied point is a no-op") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 3))
      val hash = board.zobristHash
      val after = GoRules.placeStone(board, WhitePlayer, Point(3, 3))
      assert(after.zobristHash == hash)
      assert(after.getPlayer(Point(3, 3)).contains(BlackPlayer))
    }
  }

  describe("Corner and false eyes") {
    it("detects a corner eye") {
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 2))
      assert(GoRules.doesMoveFillEye(board, BlackPlayer, Point(1, 1)))
    }

    it("does not treat a false eye as an eye when diagonals are hostile") {
      // Center (3,3): 4 orthogonal black neighbors, but only 2 friendly diagonals
      // (two white diagonals) => interior requires diagNeighbors >= 3.
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 2))
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 4))
      board = GoRules.placeStone(board, BlackPlayer, Point(4, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 4))
      assert(!GoRules.doesMoveFillEye(board, BlackPlayer, Point(3, 3)))
    }
  }
}
