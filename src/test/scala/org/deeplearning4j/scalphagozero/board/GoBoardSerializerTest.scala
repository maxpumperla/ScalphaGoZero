package org.deeplearning4j.scalphagozero.board

import org.deeplearning4j.scalphagozero.strip
import org.scalatest.funspec.AnyFunSpec

class GoBoardSerializerTest extends AnyFunSpec {

  describe("Serialize a board") {
    var board = GoBoard(9)
    it("should have this format") {
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(3, 3))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(5, 4))

      assertResult(strip("""------------
                     | 9 .........
                     | 8 .XX......
                     | 7 ..O......
                     | 6 .........
                     | 5 ...O.....
                     | 4 .........
                     | 3 .........
                     | 2 .........
                     | 1 .........
                     |   ABCDEFGHI
                     |------------""")) { board.toString }
    }
  }

  describe("Serialize another board") {
    var board = GoBoard(9)
    it("should have this format") {
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1))
      board = GoRules.placeStone(board, WhitePlayer, Point(3, 3))
      board = GoRules.placeStone(board, BlackPlayer, Point(2, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(5, 4))

      assertResult(strip("""------------
                           | 9 X........
                           | 8 ..X......
                           | 7 ..O......
                           | 6 .........
                           | 5 ...O.....
                           | 4 .........
                           | 3 .........
                           | 2 .........
                           | 1 .........
                           |   ABCDEFGHI
                           |------------""")) { board.toString }
    }

  }

  describe("empty and multi-string boards") {
    it("serializes an empty 5x5 board") {
      val board = GoBoard(5)
      assertResult(strip("""--------
                     | 5 .....
                     | 4 .....
                     | 3 .....
                     | 2 .....
                     | 1 .....
                     |   ABCDE
                     |--------""")) { board.toString }
    }

    it("serializes multiple GoStrings after a capture") {
      // Two disjoint black stones, white surrounds and captures one black stone,
      // leaving black (top-left) + white string(s) and an empty capture point.
      var board = GoBoard(5)
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 1)) // stays
      board = GoRules.placeStone(board, BlackPlayer, Point(3, 3)) // will be captured
      board = GoRules.placeStone(board, WhitePlayer, Point(2, 3))
      board = GoRules.placeStone(board, WhitePlayer, Point(3, 2))
      board = GoRules.placeStone(board, WhitePlayer, Point(3, 4))
      board = GoRules.placeStone(board, WhitePlayer, Point(4, 3)) // captures black at 3,3

      assert(board.getPlayer(Point(3, 3)).isEmpty)
      assert(board.getPlayer(Point(1, 1)).contains(BlackPlayer))
      assertResult(strip("""--------
                     | 5 X....
                     | 4 ..O..
                     | 3 .O.O.
                     | 2 ..O..
                     | 1 .....
                     |   ABCDE
                     |--------""")) { board.toString }
    }
  }
}
