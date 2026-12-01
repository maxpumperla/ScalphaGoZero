package org.deeplearning4j.scalphagozero.agents

import org.deeplearning4j.scalphagozero.board.{ GameState, Move }

/**
  * Tree node of an AlphaGo Zero game tree.
  *
  * @param gameState current game state
  * @param value value of this node
  * @param priors Map of moves to prior values (estimated by policy network)
  * @param parent optional parent of this node. All nodes have parents except the root.
  * @param lastMove optional last played move that led directly to the game state represented by this node.
  */
class ZeroTreeNode(
    val gameState: GameState,
    val value: Double,
    priors: Map[Move, Double],
    val parent: Option[ZeroTreeNode],
    val lastMove: Option[Move]
) {

  var totalVisitCount: Int = 1

  private var children: Map[Move, ZeroTreeNode] = Map()

  /**
    * Add valid child moves for all valid moves (except for pass).
    * This is the expansion phase of the MCTS algorithm.
    * For example, there are 26 priors for a 5x5 board (the last is pass)
    */
  var branches: Map[Move, Branch] = {
    priors
      .foldLeft(Map.empty[Move, Branch]) {
        case (acc, (move, prior)) =>
          if (gameState.isValidMove(move))
            acc + (move -> Branch(prior))
          else acc
      }
  }

  /** Moves in stable board order (not HashMap iteration order). */
  def moves: List[Move] =
    branches.keys.toList.sortBy {
      case Move.Play(p) => (0, p.row, p.col)
      case Move.Pass    => (1, 0, 0)
      case Move.Resign  => (2, 0, 0)
    }

  def addChild(move: Move, childNode: ZeroTreeNode): Unit = children += (move -> childNode)

  def getChild(move: Move): Option[ZeroTreeNode] = children.get(move)

  def hasChild(move: Move): Boolean = children.contains(move)

  def recordVisit(move: Move, value: Double): Unit = {
    totalVisitCount += 1
    if (branches.contains(move)) {
      val b = branches(move)
      val updatedBranch = Branch(b.prior, b.visitCount + 1, b.totalValue + value)
      branches += (move -> updatedBranch)
    }
  }

  /** Inverse of [[recordVisit]] for the same move and value. */
  def undoVisit(move: Move, value: Double): Unit = {
    totalVisitCount -= 1
    if (branches.contains(move)) {
      val b = branches(move)
      val updatedBranch = Branch(b.prior, b.visitCount - 1, b.totalValue - value)
      branches += (move -> updatedBranch)
    }
  }

  def expectedValue(move: Move): Double = {
    val branch = branches(move)
    branch.visitCount match {
      case 0 => 0.0
      case _ => branch.totalValue / branch.visitCount.toDouble
    }
  }

  def prior(move: Move): Double = branches(move).prior

  def visitCount(move: Move): Int = if (branches.contains(move)) branches(move).visitCount else 0

  /**
    * Mix Dirichlet noise into root priors: P' = (1-ε)P + ε·Dir(α).
    * Renormalizes so branch priors sum to 1. No-op when there are no branches.
    */
  def applyDirichletNoise(epsilon: Double, alpha: Double, rnd: scala.util.Random): Unit = {
    val ms = moves
    if (ms.isEmpty || epsilon <= 0.0) return
    val noise = Dirichlet.sample(alpha, ms.size, rnd)
    ms.zipWithIndex.foreach { case (m, i) =>
      val b = branches(m)
      branches += (m -> b.copy(prior = (1.0 - epsilon) * b.prior + epsilon * noise(i)))
    }
    val sum = ms.map(prior).sum
    if (sum > 0.0) {
      ms.foreach { m =>
        val b = branches(m)
        branches += (m -> b.copy(prior = b.prior / sum))
      }
    }
  }

  /**
    * @return the tree serialized with pre-order traversal
    */
  override def toString: String = toString("")
  def toString(indent: String): String = {
    var s = indent + gameState.nextPlayer.other.toString + " " + lastMove + " totVisits:" + totalVisitCount +
      " val:" + value + " numkids:" + children.size + "\n"

    //s += indent + " (" + branches.mkString(", ") + " )\n"
    for (c <- children) {
      s += c._2.toString(indent + "  ")
    }
    s
  }
}
