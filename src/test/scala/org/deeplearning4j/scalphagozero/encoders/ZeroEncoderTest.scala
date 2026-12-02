package org.deeplearning4j.scalphagozero.encoders

import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.board._
import org.deeplearning4j.scalphagozero.ml.Tensors
import org.deeplearning4j.scalphagozero.strip
import org.scalatest.funspec.AnyFunSpec

class ZeroEncoderTest extends AnyFunSpec {

  private def planeSum(data: Array[Float], plane: Int, size: Int, channels: Int = 11): Float = {
    var s = 0f
    for (r <- 0 until size; c <- 0 until size)
      s += Tensors.getNCHW(data, plane, r, c, channels, size, size)
    s
  }

  describe("Agent Encoding") {

    val encoder = new ZeroEncoder(5)

    it("encoding pass") {
      assert(encoder.encodeMove(Move.Pass) == 25)
    }

    val moves = Seq(Point(1, 1), Point(2, 3), Point(3, 2), Point(3, 3), Point(5, 5)).map(m => Play(m)) :+ Move.Pass

    it("cannot encode resignation") {
      assertThrows[IllegalArgumentException] {
        encoder.encodeMove(Move.Resign)
      }
    }

    for (move <- moves) {
      it("Decoding the encoded move " + move + " should be that same move.") {
        assert(encoder.decodeMoveIndex(encoder.encodeMove(move)) == move)
      }
    }
  }

  describe("Simple 5x5 Board encoding") {
    val encoder = new ZeroEncoder(5)
    val gameState = createSimple5x5GameState()
    val a: Array[Float] = encoder.encode(gameState)

    it("encoded shape is") {
      assertResult("1, 11, 5, 5") { encoder.encodeShape.mkString(", ") }
      assert(a.length == 1 * 11 * 5 * 5)
    }

    it("encodes as") {
      val expLayers = Seq(
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 1, 0, 0""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0""",
        """0, 1, 0, 1, 0
        |1, 1, 1, 1, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 1
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 1, 1, 0, 0
        |0, 1, 0, 1, 0
        |0, 1, 0, 1, 0""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0""",
        """1, 1, 1, 1, 1
        |1, 1, 1, 1, 1
        |1, 1, 1, 1, 1
        |1, 1, 1, 1, 1
        |1, 1, 1, 1, 1""",
        """0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0
        |0, 0, 0, 0, 0"""
      ).map(strip(_))

      for (i <- 0 until 11) {
        assertResult(expLayers(i)) {
          Tensors.planeToString(a, i, channels = 11, size = 5)
        }
      }
    }
  }

  describe("5x5 Board encoding (with ko)") {
    val encoder = new ZeroEncoder(5)
    val gameState = create5x5GameStateWithKo()
    val a: Array[Float] = encoder.encode(gameState)

    it("encoded shape is") {
      assertResult("1, 11, 5, 5") { encoder.encodeShape.mkString(", ") }
      assert(a.length == 1 * 11 * 5 * 5)
    }

    it("encodes as") {
      val expLayers = Seq(
        """0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 1, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 1
          |0, 0, 0, 0, 1
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 1
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
          |0, 1, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
          |0, 0, 0, 1, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 1, 0
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 1, 1, 0, 0
          |0, 1, 0, 0, 0
          |0, 0, 0, 0, 0""",
        """0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0""",
        """1, 1, 1, 1, 1
          |1, 1, 1, 1, 1
          |1, 1, 1, 1, 1
          |1, 1, 1, 1, 1
          |1, 1, 1, 1, 1""",
        """0, 0, 0, 0, 0
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 1
          |0, 0, 0, 0, 0
          |0, 0, 0, 0, 0"""
      ).map(strip(_))

      for (i <- 0 until 11) {
        assertResult(expLayers(i)) {
          Tensors.planeToString(a, i, channels = 11, size = 5)
        }
      }
    }
  }

  describe("Komi and to-play planes") {
    it("fills plane 9 when Black is to play (opponent gets komi)") {
      val encoder = ZeroEncoder(5)
      val tensor = encoder.encode(GameState.newGame(5))
      assert(planeSum(tensor, 9, 5) == 25.0f)
      assert(planeSum(tensor, 8, 5) == 0.0f)
    }

    it("fills plane 8 when White is to play (we get komi)") {
      val encoder = ZeroEncoder(5)
      val afterBlack = GameState.newGame(5).applyMove(Play(3, 3))
      assert(afterBlack.nextPlayer == WhitePlayer)
      val tensor = encoder.encode(afterBlack)
      assert(planeSum(tensor, 8, 5) == 25.0f)
      assert(planeSum(tensor, 9, 5) == 0.0f)
    }
  }

  describe("Liberty plane assignment (code behavior)") {
    it("puts a lone Black stone (Black to play) into plane 7 (4+ liberties, ours)") {
      val encoder = ZeroEncoder(5)
      val state = GameState.newGame(5).applyMove(Play(3, 3))
      val whiteToPlay = encoder.encode(state)
      assert(Tensors.getNCHW(whiteToPlay, 3, 2, 2, 11, 5, 5) == 1.0f)

      val board = GoRules.placeStone(GoBoard(5), BlackPlayer, Point(3, 3))
      val blackToPlay = GameState(board, BlackPlayer)
      val tensor = encoder.encode(blackToPlay)
      assert(Tensors.getNCHW(tensor, 7, 2, 2, 11, 5, 5) == 1.0f)
      assert(Tensors.getNCHW(tensor, 3, 2, 2, 11, 5, 5) == 0.0f)
    }

    it("puts a 1-liberty opponent stone into plane 0") {
      val encoder = ZeroEncoder(5)
      var board = GoBoard(5)
      board = GoRules.placeStone(board, WhitePlayer, Point(1, 1))
      board = GoRules.placeStone(board, BlackPlayer, Point(1, 2))
      val state = GameState(board, BlackPlayer)
      val tensor = encoder.encode(state)
      assert(Tensors.getNCHW(tensor, 0, 0, 0, 11, 5, 5) == 1.0f)
    }
  }

  describe("Board-size variants") {
    it("defaults to 19x19") {
      val encoder = ZeroEncoder()
      assert(encoder.boardSize == 19)
      assert(encoder.numMoves == 19 * 19 + 1)
      assert(encoder.encodeMove(Move.Pass) == 19 * 19)
    }

    it("encodes empty 9x9 with correct shape and pass index") {
      val encoder = ZeroEncoder(9)
      val tensor = encoder.encode(GameState.newGame(9))
      assertResult("1, 11, 9, 9") { encoder.encodeShape.mkString(", ") }
      assert(tensor.length == 1 * 11 * 9 * 9)
      assert(encoder.numMoves == 82)
      assert(encoder.encodeMove(Move.Pass) == 81)
      assert(encoder.decodeMoveIndex(0) == Play(1, 1))
      assert(encoder.decodeMoveIndex(80) == Play(9, 9))
    }

    it("encodes empty 13x13 with correct shape and pass index") {
      val encoder = ZeroEncoder(13)
      val tensor = encoder.encode(GameState.newGame(13))
      assert(encoder.numMoves == 170)
      assert(encoder.encodeShape.sameElements(Array(1, 11, 13, 13)))
      assert(tensor.length == 1 * 11 * 13 * 13)
      assert(encoder.encodeMove(Move.Pass) == 169)
      assert(encoder.decodeMoveIndex(169) == Move.Pass)
      assert(encoder.decodeMoveIndex(0) == Play(1, 1))
      assert(encoder.decodeMoveIndex(12) == Play(1, 13))
      assert(encoder.decodeMoveIndex(168) == Play(13, 13))
      assert(encoder.encodeMove(Play(1, 1)) == 0)
      assert(encoder.encodeMove(Play(13, 13)) == 168)
    }

    it("rejects out-of-range move indices") {
      val encoder = ZeroEncoder(5)
      intercept[IllegalArgumentException] {
        encoder.decodeMoveIndex(-1)
      }
      intercept[IllegalArgumentException] {
        encoder.decodeMoveIndex(encoder.numMoves)
      }
    }
  }

  describe("Ko plane") {
    it("marks exactly one ko point on plane 10") {
      val encoder = ZeroEncoder(5)
      val state = create5x5GameStateWithKo()
      val tensor = encoder.encode(state)
      assert(planeSum(tensor, 10, 5) == 1.0f)
      assert(Tensors.getNCHW(tensor, 10, 2, 4, 11, 5, 5) == 1.0f)
    }
  }

  private def createSimple5x5GameState(): GameState = {
    var state = GameState(GoBoard(5), BlackPlayer)
    state = state.applyMove(Play(3, 3))
    state = state.applyMove(Play(2, 3))
    state = state.applyMove(Play(3, 2))
    state = state.applyMove(Play(2, 2))
    state = state.applyMove(Play(4, 2))
    state = state.applyMove(Play(2, 1))
    state = state.applyMove(Play(4, 4))
    state = state.applyMove(Play(5, 3))
    state = state.applyMove(Play(5, 2))
    state = state.applyMove(Play(2, 4))
    state = state.applyMove(Play(3, 5))
    state = state.applyMove(Play(1, 4))
    state = state.applyMove(Play(5, 4))
    state = state.applyMove(Play(1, 2))
    state
  }

  private def create5x5GameStateWithKo(): GameState = {
    var state = GameState(GoBoard(5), BlackPlayer)
    state = state.applyMove(Play(3, 3))
    state = state.applyMove(Play(3, 4))
    state = state.applyMove(Play(2, 4))
    state = state.applyMove(Play(2, 5))
    state = state.applyMove(Play(4, 4))
    state = state.applyMove(Play(1, 5))
    state = state.applyMove(Play(4, 2))
    state = state.applyMove(Play(4, 5))
    state = state.applyMove(Play(3, 5))
    state = state.applyMove(Play(2, 2))
    state = state.applyMove(Play(3, 2))
    state = state.applyMove(Play(3, 4))
    state
  }
}
