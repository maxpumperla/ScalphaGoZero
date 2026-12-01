package org.deeplearning4j.scalphagozero.ml

/** Helpers for row-major NCHW float tensors used across encoder / experience / adapters. */
object Tensors {

  def product(shape: Array[Int]): Int = shape.foldLeft(1)(_ * _)

  /** Flat index for NCHW layout. */
  def nchwIndex(c: Int, row: Int, col: Int, channels: Int, height: Int, width: Int, batch: Int = 0): Int =
    batch * (channels * height * width) + c * (height * width) + row * width + col

  def getNCHW(data: Array[Float], c: Int, row: Int, col: Int, channels: Int, height: Int, width: Int, batch: Int = 0)
      : Float =
    data(nchwIndex(c, row, col, channels, height, width, batch))

  def setNCHW(
      data: Array[Float],
      value: Float,
      c: Int,
      row: Int,
      col: Int,
      channels: Int,
      height: Int,
      width: Int,
      batch: Int = 0
  ): Unit =
    data(nchwIndex(c, row, col, channels, height, width, batch)) = value

  /** Concatenate along batch (axis 0) for equal trailing shapes. */
  def concatBatch(chunks: Seq[Array[Float]], perItemShape: Array[Int]): (Array[Float], Array[Int]) = {
    require(chunks.nonEmpty, "concatBatch requires at least one chunk")
    val itemLen = product(perItemShape)
    chunks.foreach(a => require(a.length == itemLen, s"chunk length ${a.length} != $itemLen"))
    val n = chunks.size
    val out = new Array[Float](n * itemLen)
    var offset = 0
    chunks.foreach { a =>
      System.arraycopy(a, 0, out, offset, itemLen)
      offset += itemLen
    }
    (out, Array(n) ++ perItemShape)
  }

  def planeToString(data: Array[Float], plane: Int, channels: Int, size: Int, batch: Int = 0): String = {
    val rows = (0 until size).map { r =>
      (0 until size).map(c => getNCHW(data, plane, r, c, channels, size, size, batch).toInt.toString).mkString(", ")
    }
    rows.mkString("\n")
  }
}
