package org.deeplearning4j.scalphagozero.board

/**
  * Board physics and rule/heuristic queries for Go.
  * Operates on immutable [[GoBoard]] snapshots; does not own game history (ko via past states lives in [[GameState]]).
  *
  * @author Max Pumperla
  * @author Barry Becker
  */
object GoRules {

  def placeStone(board: GoBoard, player: Player, point: Point): GoBoard = {
    val boundsChecker = GoBoardBoundsChecker.get(board.size)
    assert(boundsChecker.inBounds(point), point.toString + " was not on the grid!")

    if (board.grid.getString(point).isDefined) {
      println(" Illegal move attempted at: " + point.toString + ". Already occupied: " + board.grid.getString(point).get)
      board
    } else makeValidStonePlacement(board, player, point)
  }

  private def makeValidStonePlacement(board: GoBoard, player: Player, point: Point): GoBoard = {
    val neighborMap = NeighborTables.getNbrTable(board.size)
    val (initialGrid, stringsToRemove) = determineStringsToRemove(board, player, point)
    var newGrid = initialGrid

    var newBlackCaptures = board.blackCaptures
    var newWhiteCaptures = board.whiteCaptures
    stringsToRemove.foreach(str => {
      player match {
        case BlackPlayer => newBlackCaptures += str.size
        case WhitePlayer => newWhiteCaptures += str.size
      }
      newGrid = newGrid.removeString(str, neighborMap)
    })

    GoBoard(board.size, newGrid, newBlackCaptures, newWhiteCaptures)
  }

  def isSelfCapture(board: GoBoard, player: Player, point: Point): Boolean = {
    val neighborMap = NeighborTables.getNbrTable(board.size)
    val neighbors = neighborMap(point)
    // Empty neighbor => has a liberty after play => not self-capture
    if (neighbors.exists(n => board.grid.getString(n).isEmpty)) false
    // Capturing an adjacent opponent group with one liberty => not self-capture
    else if (
      neighbors.exists { n =>
        board.grid.getString(n) match {
          case Some(opp) if opp.player != player && opp.numLiberties == 1 => true
          case _                                                         => false
        }
      }
    ) false
    else {
      val friendlyStrings = neighbors.flatMap { n =>
        board.grid.getString(n).filter(_.player == player)
      }
      friendlyStrings.forall(_.numLiberties == 1)
    }
  }

  private def determineStringsToRemove(board: GoBoard, player: Player, point: Point): (Grid, Set[GoString]) = {
    val neighborMap = NeighborTables.getNbrTable(board.size)
    // 1. Examine adjacent points
    var adjacentSameColor = Set[GoString]()
    var adjacentOppositeColor = Set[GoString]()
    var liberties = Set[Point]()

    for (neighbor: Point <- neighborMap(point)) {
      board.grid.getString(neighbor) match {
        case None                                        => liberties += neighbor
        case Some(goString) if goString.player == player => adjacentSameColor += goString
        case Some(goString)                              => adjacentOppositeColor += goString
      }
    }

    // 2. Merge any strings of the same color adjacent to the placed stone
    adjacentSameColor += GoString(player, Set(point), liberties)
    val newString: GoString = adjacentSameColor.reduce(_.mergedWith(_))
    var newGrid = board.grid.updateStringWhenAddingStone(point, newString)

    // 3. Reduce liberties of any adjacent strings of the opposite color.
    // 4. If any opposite color strings now have zero liberties, remove them.
    var stringsToRemove = Set[GoString]()
    for (otherColorString: GoString <- adjacentOppositeColor) {
      val otherString = otherColorString.withoutLiberty(point)
      if (otherString.numLiberties > 0) {
        newGrid = newGrid.replaceString(otherString)
      } else stringsToRemove += otherString
    }
    (newGrid, stringsToRemove)
  }

  /**
    * A player should never fill her own eye, but determining a true eye is not that easy.
    * Orthogonal neighbors are counted first; if they cannot meet the corner/edge/center
    * thresholds even with all possible diagonals, skip diagonal / ancillary-diagonal work (#39).
    * @return true if the specified play fills that player's eye
    */
  def doesMoveFillEye(board: GoBoard, player: Player, point: Point): Boolean = {
    val boundsChecker = GoBoardBoundsChecker.get(board.size)
    val neighborMap = NeighborTables.getNbrTable(board.size)
    val diagonalMap = NeighborTables.getDiagnonalTable(board.size)
    val neighbors = findNumNeighbors(board, player, point, neighborMap)

    // Max diagonals: corner 1, edge 2, center 4. Early-out when ortho count cannot succeed.
    if (boundsChecker.isCorner(point)) {
      if (neighbors < 2) return false
    } else if (boundsChecker.isEdge(point)) {
      if (neighbors < 3) return false
    } else if (neighbors != 4) {
      return false
    }

    val diagNeighbors = findNumNeighbors(board, player, point, diagonalMap)
    val allNbrs = neighbors + diagNeighbors

    point match {
      case cornerPt if boundsChecker.isCorner(cornerPt) => allNbrs == 3
      case edgePt if boundsChecker.isEdge(edgePt)       => allNbrs == 5
      case _                                            => neighbors == 4 && diagNeighbors >= 3
    }
  }

  /**
    * @return the number of neighbors that are either the same color stone or an eye for that group
    */
  private def findNumNeighbors(board: GoBoard, player: Player, point: Point, nbrMap: NeighborMap): Int =
    nbrMap(point).count(neighbor => {
      val str = board.grid.getString(neighbor)
      (str.isDefined && str.get.player == player) || (str.isEmpty && isAncillaryEye(board, player, neighbor))
    })

  private def isAncillaryEye(board: GoBoard, player: Player, point: Point): Boolean = {
    val boundsChecker = GoBoardBoundsChecker.get(board.size)
    val neighborMap = NeighborTables.getNbrTable(board.size)
    val diagonalMap = NeighborTables.getDiagnonalTable(board.size)
    val neighbors = neighborMap.findNumTrueNeighbors(player, point, board.grid)
    val diagNeighbors = diagonalMap.findNumTrueNeighbors(player, point, board.grid)
    val allNbrs = neighbors + diagNeighbors

    point match {
      case cornerPt if boundsChecker.isCorner(cornerPt) => allNbrs == 2
      case edgePt if boundsChecker.isEdge(edgePt)       => allNbrs == 4
      case _                                            => neighbors == 4 && diagNeighbors >= 2
    }
  }

  /** @return true if player playing at point will capture stones */
  def willCapture(board: GoBoard, player: Player, point: Point): Boolean = {
    val neighborMap = NeighborTables.getNbrTable(board.size)
    neighborMap(point).exists { pt =>
      {
        val nbrStr = board.grid.getString(pt)
        nbrStr.isDefined && nbrStr.get.player != player && nbrStr.get.numLiberties == 1
      }
    }
  }
}
