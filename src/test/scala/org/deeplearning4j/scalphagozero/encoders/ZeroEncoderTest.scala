package org.deeplearning4j.scalphagozero.encoders

import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.board._
import org.nd4j.linalg.api.ndarray.INDArray
import org.scalatest.funspec.AnyFunSpec
import org.deeplearning4j.scalphagozero.strip

class ZeroEncoderTest extends AnyFunSpec {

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
    val a: INDArray = encoder.encode(gameState)

    it("encoded shape is") {
      assertResult("1, 11, 5, 5") { a.shape().mkString(", ") }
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

      val b = a.slice(0)

      for (i <- 1 to 11) {
        //println("layer " + i)
        //println(b.slice(i).toIntMatrix.map(_.mkString(", ")).mkString("\n"))
        assertResult(expLayers(i - 1)) {
          b.slice((i - 1).toLong).toIntMatrix.map(_.mkString(", ")).mkString("\n")
        }
      }
    }
  }

  describe("5x5 Board encoding (with ko)") {
    val encoder = new ZeroEncoder(5)
    val gameState = create5x5GameStateWithKo()
    val a: INDArray = encoder.encode(gameState)

    it("encoded shape is") {
      assertResult("1, 11, 5, 5") { a.shape().mkString(", ") }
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
          |0, 0, 0, 0, 0""" // there is one here somewhere to indicate the ko
      ).map(strip(_))

      val b = a.slice(0)

      for (i <- 1 to 11) {
        //println("layer " + i)
        //println(b.slice(i - 1).toIntMatrix.map(_.mkString(", ")).mkString("\n"))
        assertResult(expLayers(i - 1)) {
          b.slice((i - 1).toLong).toIntMatrix.map(_.mkString(", ")).mkString("\n")
        }
      }
    }
  }

  describe("Komi and to-play planes") {
    it("fills plane 9 when Black is to play (opponent gets komi)") {
      val encoder = ZeroEncoder(5)
      val tensor = encoder.encode(GameState.newGame(5)).slice(0)
      assert(tensor.slice(9).sumNumber().doubleValue() == 25.0)
      assert(tensor.slice(8).sumNumber().doubleValue() == 0.0)
    }

    it("fills plane 8 when White is to play (we get komi)") {
      val encoder = ZeroEncoder(5)
      val afterBlack = GameState.newGame(5).applyMove(Play(3, 3))
      assert(afterBlack.nextPlayer == WhitePlayer)
      val tensor = encoder.encode(afterBlack).slice(0)
      assert(tensor.slice(8).sumNumber().doubleValue() == 25.0)
      assert(tensor.slice(9).sumNumber().doubleValue() == 0.0)
    }
  }

  describe("Liberty plane assignment (code behavior)") {
    // Code puts opponent stones in planes 0-3 and nextPlayer stones in 4-7.
    it("puts a lone Black stone (Black to play) into plane 7 (4+ liberties, ours)") {
      val encoder = ZeroEncoder(5)
      val state = GameState.newGame(5).applyMove(Play(3, 3))
      // After Black plays, White to play — Black is opponent => planes 0-3
      val whiteToPlay = encoder.encode(state).slice(0)
      assert(whiteToPlay.getDouble(3, 2, 2) == 1.0) // plane 3 = opp 4+ liberties at (3,3)

      // Encode before that move from Black's perspective via fresh board with Black to play
      // and a pre-placed black stone using GoBoard directly:
      val board = GoBoard(5).placeStone(BlackPlayer, Point(3, 3))
      val blackToPlay = GameState(board, BlackPlayer)
      val tensor = encoder.encode(blackToPlay).slice(0)
      assert(tensor.getDouble(7, 2, 2) == 1.0) // plane 7 = our 4+ liberties
      assert(tensor.getDouble(3, 2, 2) == 0.0)
    }

    it("puts a 1-liberty opponent stone into plane 0") {
      val encoder = ZeroEncoder(5)
      // White stone in corner with one liberty, Black to play
      var board = GoBoard(5)
      board = board.placeStone(WhitePlayer, Point(1, 1))
      board = board.placeStone(BlackPlayer, Point(1, 2))
      // liberties of white at (1,1): only (2,1) remains
      val state = GameState(board, BlackPlayer)
      val tensor = encoder.encode(state).slice(0)
      assert(tensor.getDouble(0, 0, 0) == 1.0) // opp 1-liberty plane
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
      assertResult("1, 11, 9, 9") { tensor.shape().mkString(", ") }
      assert(encoder.numMoves == 82)
      assert(encoder.encodeMove(Move.Pass) == 81)
      assert(encoder.decodeMoveIndex(0) == Play(1, 1))
      assert(encoder.decodeMoveIndex(80) == Play(9, 9))
    }
  }

  describe("Ko plane") {
    it("marks exactly one ko point on plane 10") {
      val encoder = ZeroEncoder(5)
      val state = create5x5GameStateWithKo()
      val tensor = encoder.encode(state).slice(0)
      val koPlane = tensor.slice(10)
      assert(koPlane.sumNumber().doubleValue() == 1.0)
      // After white retakes at (3,4), black to play cannot immediately recapture at (3,5)
      assert(koPlane.getDouble(2L, 4L) == 1.0) // row 3,col 5 zero-based (2,4)
    }
  }

  // 5 .O.O.
  // 4 OOOO.
  // 3 .XX.X
  // 2 .X.X.
  // 1 .XOX.
  //   ABCDE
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
    //println(state.board)
    state
  }

  // 5 ....O
  // 4 .O.XO
  // 3 .XXO.
  // 2 .X.XO
  // 1 .....
  //   ABCDE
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
    state = state.applyMove(Play(3, 5)) // black takes the ko initially
    state = state.applyMove(Play(2, 2)) // white threat
    state = state.applyMove(Play(3, 2)) // black responds
    state = state.applyMove(Play(3, 4)) // white retakes the ko
    //println(state)
    state
  }
}
