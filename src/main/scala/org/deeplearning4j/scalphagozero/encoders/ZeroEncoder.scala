package org.deeplearning4j.scalphagozero.encoders

import org.deeplearning4j.scalphagozero.board._
import org.deeplearning4j.scalphagozero.ml.Tensors

/**
  * AlphaGo Zero Go board encoder, an eleven-plane encoder structured as follows:
  *
  * Planes 0 - 3: Our stones with 1, 2, 3 and 4+ liberties
  * Planes 4 - 7: Opponent stones with 1, 2, 3 and 4+ liberties
  * Plane      8: All ones if we get Komi
  * Plane      9: All ones if opponent gets Komi
  * Plane     10: Indicates moves illegal due to Ko
  *
  * @author Max Pumperla
  */
final class ZeroEncoder(boardSize: Int) extends Encoder(boardSize, 11) {

  override val name: String = "AlphaGoZero"

  val numMoves: Int = numberOfPoints + 1

  /**
    * Encode the current game state as board tensor (batched NCHW floats).
    */
  override def encode(gameState: GameState): Array[Float] = {
    val channels = numPlanes
    val data = new Array[Float](Tensors.product(encodeShape))
    val nextPlayer: Player = gameState.nextPlayer

    val komiPlane = nextPlayer match {
      case WhitePlayer => 8
      case BlackPlayer => 9
    }
    for (row <- 0 until boardSize; col <- 0 until boardSize)
      Tensors.setNCHW(data, 1f, komiPlane, row, col, channels, boardSize, boardSize)

    for (row <- 0 until boardSize) {
      for (col <- 0 until boardSize) {
        val p = Point(row + 1, col + 1)
        val goString: Option[GoString] = gameState.board.getGoString(p)

        goString match {
          case None =>
            if (gameState.doesMoveViolateKo(nextPlayer, Move.Play(p)))
              Tensors.setNCHW(data, 1f, 10, row, col, channels, boardSize, boardSize)
          case Some(string) =>
            var libertyPlane = Math.min(4, string.numLiberties) - 1
            if (string.player == nextPlayer)
              libertyPlane += 4
            Tensors.setNCHW(data, 1f, libertyPlane, row, col, channels, boardSize, boardSize)
        }
      }
    }
    data
  }

  override def encodeMove(move: Move): Int =
    move match {
      case Move.Play(point) => boardSize * (point.row - 1) + (point.col - 1)
      case Move.Pass        => numberOfPoints
      case _                => throw new IllegalArgumentException("Cannot encode resign move")
    }

  override def decodeMoveIndex(index: Int): Move = {
    require(index >= 0 && index <= numberOfPoints, s"move index $index out of range [0, $numberOfPoints]")
    if (index == numberOfPoints) {
      Move.Pass
    } else {
      val row = index / boardSize
      val col = index % boardSize
      Move.Play(Point(row + 1, col + 1))
    }
  }
}

object ZeroEncoder {
  def apply(): ZeroEncoder = new ZeroEncoder(19)
  def apply(boardSize: Int): ZeroEncoder = new ZeroEncoder(boardSize)
}
