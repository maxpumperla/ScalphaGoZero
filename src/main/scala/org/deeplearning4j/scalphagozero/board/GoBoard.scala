package org.deeplearning4j.scalphagozero.board

/**
  * Immutable Go board snapshot. Internally, a grid keeps track of the strings at each vertex.
  * Placement and rule queries live in [[GoRules]].
  *
  * @param size the size of the go board. Values of 5, 9, 13, 17, 19, or 25 are reasonable.
  * @param grid manages association of stones with parent strings.
  * @author Max Pumperla
  * @author Barry Becker
  */
case class GoBoard(size: Int, grid: Grid = Grid(), blackCaptures: Int = 0, whiteCaptures: Int = 0) {

  private val serializer = new GoBoardSerializer()
  private val boundsChecker = GoBoardBoundsChecker.get(size)

  def inBounds(point: Point): Boolean = boundsChecker.inBounds(point)
  def getPlayer(point: Point): Option[Player] = grid.getPlayer(point)
  def getGoString(point: Point): Option[GoString] = grid.getString(point)
  def zobristHash: Long = grid.hash

  override def toString: String = serializer.serialize(this)
}
