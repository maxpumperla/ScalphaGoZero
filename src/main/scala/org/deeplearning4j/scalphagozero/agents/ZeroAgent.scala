package org.deeplearning4j.scalphagozero.agents

import org.deeplearning4j.scalphagozero.board.{ GameState, Move }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.experience.{ ZeroExperienceBuffer, ZeroExperienceCollector }
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, TrainingBatch }
import org.deeplearning4j.scalphagozero.util.ObjectSizer

import scala.util.Random
import ZeroAgent.{ DEBUG, getMemMB }

/**
  * AlphaGo Zero agent, main workhorse of this project. ZeroAgent implements the characteristic combination of
  * tree search with reinforcement learning that lead to breakthrough results for the game of Go (AlphaGo Zero)
  * and other board games like chess (Alpha Zero).
  *
  * @param model         policy/value network (backend-neutral)
  * @param encoder       ZeroEncoder instance to feed data into the model
  * @param roundsPerMove roll-outs per move
  * @param c             constant to multiply score by (defaults to 2.0)
  * @author Max Pumperla
  * @author Barry Becker
  */
class ZeroAgent(
    val model: PolicyValueModel,
    val encoder: ZeroEncoder,
    val roundsPerMove: Int = 100,
    val c: Double = 2.0,
    val rand: Random = RND
) extends Agent {

  var collector: ZeroExperienceCollector = new ZeroExperienceCollector()
  private val nodeCreator = new ZeroTreeNodeCreator(model, encoder)
  private val mcPlayer = MonteCarloPlayer(nodeCreator, rand)

  def retrieveAndClearCollector(): ZeroExperienceCollector = {
    val c = collector
    collector = new ZeroExperienceCollector()
    c
  }

  override def selectMove(gameState: GameState): Move = {
    var startTime: Long = 0
    if (DEBUG) {
      println("---> starting selectedMove with free mem(MB) = " + getMemMB)
      startTime = System.currentTimeMillis()
    }
    val root = nodeCreator.createNode(gameState)

    for (_ <- 0 until roundsPerMove) {
      var node: Option[ZeroTreeNode] = Some(root)
      var nextMove: Move = selectBranch(node.get)
      while (node.get.hasChild(nextMove)) {
        node = node.get.getChild(nextMove)
        nextMove = selectBranch(node.get)
      }

      val newState: GameState = node.get.gameState.applyMove(nextMove)
      val childNode = nodeCreator.createNode(newState, Some(nextMove), node)
      var move: Option[Move] = Some(nextMove)

      var value =
        if (nextMove != Move.Pass && !node.get.gameState.lastMove.contains(Move.Pass))
          -childNode.value
        else -mcPlayer.valueFromMCPlayout(childNode)

      while (node.isDefined && move.isDefined) {
        node.get.recordVisit(move.get, value)
        move = node.get.lastMove
        node = node.get.parent
        value = -value
      }
    }

    recordVisitCounts(root)

    val validMoves = root.moves.filter(m => m != Move.Pass && gameState.isValidMove(m))
    val selected = selectValidNextMove(validMoves, root)
    if (DEBUG) {
      println("totalVisitCt = " + root.totalVisitCount)
      println("Selected " + selected + " from these valid moves:  ")
      println(validMoves.map(m => (m, root.visitCount(m))).mkString(", "))
      println("Time to select move (sec): " + (System.currentTimeMillis() - startTime) / 1000)
      println("<--- ending selectedMove with memMB = " + getMemMB)
    }

    selected
  }

  private def recordVisitCounts(root: ZeroTreeNode): Unit = {
    if (DEBUG)
      println(root)

    val rootStateTensor = encoder.encode(root.gameState)
    val visitCounts = new Array[Float](encoder.numMoves)
    for (index <- 0 until encoder.numMoves) {
      val move: Move = encoder.decodeMoveIndex(index)
      visitCounts(index) = root.visitCount(move).toFloat
    }
    collector.recordDecision(rootStateTensor, visitCounts)
  }

  private def selectValidNextMove(validMoves: Seq[Move], root: ZeroTreeNode): Move =
    if (validMoves.isEmpty) Move.Pass
    else {
      val movesWithVisitCounts = validMoves.map(m => (m, root.visitCount(m)))
      movesWithVisitCounts.maxBy { case (m, visits) => (visits, encoder.encodeMove(m)) }._1
    }

  def selectBranch(node: ZeroTreeNode): Move = {
    val totalCount = node.totalVisitCount

    def scoreBranch(move: Move): Double = {
      val q = node.expectedValue(move)
      val p = node.prior(move)
      val n = node.visitCount(move)
      q + this.c * p * Math.sqrt(totalCount.doubleValue()) / (n + 1)
    }

    if (node.moves.isEmpty) {
      Move.Pass
    } else {
      val movesWithScore = node.moves.map(m => (m, scoreBranch(m)))
      movesWithScore.maxBy { case (m, score) => (score, encoder.encodeMove(m)) }._1
    }
  }

  def train(experience: ZeroExperienceBuffer): Unit = {
    val numExamples = experience.numExamples
    val numMoves = experience.visitShape(1)
    val policyTarget = new Array[Float](numExamples * numMoves)

    for (i <- 0 until numExamples) {
      var sum = 0f
      val base = i * numMoves
      var j = 0
      while (j < numMoves) {
        sum += experience.visitCounts(base + j)
        j += 1
      }
      val denom = if (sum == 0f) 1f else sum
      j = 0
      while (j < numMoves) {
        policyTarget(base + j) = experience.visitCounts(base + j) / denom
        j += 1
      }
    }

    if (DEBUG) {
      println("numExamples: " + numExamples)
      println("The size of the modelInput (experience) is: " + ObjectSizer.getSizeKB(experience.states))
      println("model size before fit: " + ObjectSizer.getSizeKB(model))
    }

    model.fit(
      TrainingBatch(
        states = experience.states,
        stateShape = experience.stateShape,
        policyTarget = policyTarget,
        valueTarget = experience.rewards
      )
    )

    if (DEBUG) {
      println("model size after fit: " + ObjectSizer.getSizeKB(model))
    }
  }
}

object ZeroAgent {
  private val DEBUG = false
  private val RND = new Random(1)
  private def getMemMB: Long = Runtime.getRuntime.freeMemory() / 1000000
}
