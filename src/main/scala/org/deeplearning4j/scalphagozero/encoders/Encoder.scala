package org.deeplearning4j.scalphagozero.encoders

import org.deeplearning4j.scalphagozero.board.{ GameState, Move, Point }

/**
  * Base trait for Go board encoders. An encoder translates game state information
  * into backend-neutral float tensors (row-major NCHW) for neural networks.
  *
  * @param boardSize width and height of the board.
  * @param numPlanes number of layers/planes (i.e. depth) to represent colors or empties.
  * @author Max Pumperla
  */
abstract class Encoder(val boardSize: Int = 19, val numPlanes: Int) {

  def name: String

  /**
    * Encode the current game state as a batched NCHW float tensor.
    * Layout length is `1 * numPlanes * boardSize * boardSize`; shape is [[encodeShape]].
    */
  def encode(gameState: GameState): Array[Float]

  /** Shape of [[encode]] result: `(1, numPlanes, boardSize, boardSize)`. */
  final def encodeShape: Array[Int] = Array(1, numPlanes, boardSize, boardSize)

  def encodeMove(move: Move): Int

  def decodeMoveIndex(index: Int): Move

  final def pointToIndex(point: Point): Int = boardSize * point.row + point.col

  final def indexToPoint(index: Int): Point = {
    val row = index / boardSize
    val col = index % boardSize
    Point(row + 1, col + 1)
  }

  final val numberOfPoints: Int = boardSize * boardSize

  /** Unbatched plane shape `(numPlanes, boardSize, boardSize)`. */
  final val shape: Array[Int] = Array(numPlanes, boardSize, boardSize)
}
