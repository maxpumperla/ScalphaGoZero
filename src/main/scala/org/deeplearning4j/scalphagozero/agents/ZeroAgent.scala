package org.deeplearning4j.scalphagozero.agents

import org.deeplearning4j.scalphagozero.board.{ GameState, Move }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.experience.{ ZeroExperienceBuffer, ZeroExperienceCollector }
import org.deeplearning4j.scalphagozero.ml.{ InferenceService, PolicyValueModel, Prediction, TrainingBatch }
import org.deeplearning4j.scalphagozero.util.ObjectSizer

import scala.compiletime.uninitialized
import scala.util.Random
import ZeroAgent.{ DEBUG, getMemMB }

/**
  * AlphaGo Zero agent: MCTS + policy/value network.
  *
  * @param model             policy/value network (backend-neutral)
  * @param encoder           ZeroEncoder instance to feed data into the model
  * @param roundsPerMove     MCTS simulations per move
  * @param c                 PUCT exploration constant (defaults to 2.0)
  * @param rand              RNG for Dirichlet / temperature sampling
  * @param useMcPlayout      if true, use MonteCarloPlayer at leaves (legacy A/B); default network value
  * @param dirichletEpsilon  root noise mix weight (0 = off; self-play uses 0.25)
  * @param dirichletAlpha    symmetric Dirichlet concentration
  * @param temperatureMoves  plies using visit^(1/τ) sampling; then argmax
  * @param temperature       τ for early-move sampling (typically 1.0)
  * @param passOnlyIfNoLegalPlay if true, Pass is omitted from MCTS/selection while any stone play is legal
  * @param minPlyBeforePass  extra ply gate when [[passOnlyIfNoLegalPlay]] is false (legacy / tests)
  */
class ZeroAgent(
    val model: PolicyValueModel,
    val encoder: ZeroEncoder,
    val roundsPerMove: Int = 100,
    val c: Double = 2.0,
    val rand: Random = RND,
    val useMcPlayout: Boolean = false,
    val dirichletEpsilon: Double = 0.0,
    val dirichletAlpha: Double = 0.03,
    val temperatureMoves: Int = 0,
    val temperature: Double = 1.0,
    val passOnlyIfNoLegalPlay: Boolean = true,
    val minPlyBeforePass: Int = 0,
    val evalBatchSize: Int = 1,
    val inference: Option[InferenceService] = None
) extends Agent {

  /** Root of the search in progress, visible to tests after a failed batch. */
  private[agents] var searchRoot: ZeroTreeNode = uninitialized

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
    val rootPred = onePrediction(encoder.encode(gameState))
    val root = nodeCreator.createNodeFromPrediction(gameState, rootPred)
    searchRoot = root
    if (dirichletEpsilon > 0.0)
      root.applyDirichletNoise(dirichletEpsilon, dirichletAlpha, rand)

    if (evalBatchSize <= 1) {
      for (_ <- 0 until roundsPerMove)
        expandOne(root)
    } else {
      var done = 0
      while (done < roundsPerMove) {
        val k = math.min(evalBatchSize, roundsPerMove - done)
        expandBatch(root, k)
        done += k
      }
    }

    recordVisitCounts(root)

    val validMoves = selectableMoves(gameState, root.moves.filter(gameState.isValidMove))
    val ply = ZeroAgent.plyCount(gameState)
    val selected = selectValidNextMove(validMoves, root, ply)
    if (DEBUG) {
      println("totalVisitCt = " + root.totalVisitCount)
      println("Selected " + selected + " from these valid moves:  ")
      println(validMoves.map(m => (m, root.visitCount(m))).mkString(", "))
      println("Time to select move (sec): " + (System.currentTimeMillis() - startTime) / 1000)
      println("<--- ending selectedMove with memMB = " + getMemMB)
    }

    selected
  }

  /**
    * Filter resign and (by default) Pass while any stone play remains.
    * True eyes are already illegal via [[GameState.isValidMove]], so Pass becomes available
    * once only eye-fills / occupied points are left — games still end by mutual Pass.
    */
  private[agents] def selectableMoves(gameState: GameState, moves: Seq[Move]): Seq[Move] = {
    val nonResign = moves.filter(_ != Move.Resign)
    val plays = nonResign.collect { case p: Move.Play => p: Move }
    val pass = nonResign.filter(_ == Move.Pass)
    if (passOnlyIfNoLegalPlay) {
      if (plays.nonEmpty) plays
      else pass
    } else {
      val ply = ZeroAgent.plyCount(gameState)
      val passOk = ply >= minPlyBeforePass
      val filtered = nonResign.filter {
        case Move.Pass => passOk
        case _         => true
      }
      if (filtered.nonEmpty) filtered
      else pass
    }
  }

  private def onePrediction(encoded: Array[Float]): Prediction =
    inference match {
      case Some(service) => service.predict(encoded, encoder.encodeShape)
      case None          => model.predict(encoded, encoder.encodeShape)
    }

  private def expandOne(root: ZeroTreeNode): Unit = {
    var node: ZeroTreeNode = root
    var nextMove: Move = selectBranch(node)
    while (node.hasChild(nextMove)) {
      node = node.getChild(nextMove).get
      nextMove = selectBranch(node)
    }
    val newState = node.gameState.applyMove(nextMove)
    val childNode = nodeCreator.createNodeFromPrediction(
      newState,
      onePrediction(encoder.encode(newState)),
      Some(nextMove),
      Some(node)
    )
    val leafValue = if (useMcPlayout) mcPlayer.valueFromMCPlayout(childNode) else childNode.value
    backup(node, nextMove, leafValue)
  }

  private final class PendingLeaf(
      val node: ZeroTreeNode,
      val move: Move,
      val edges: List[(ZeroTreeNode, Move)],
      val newState: GameState,
      val encoded: Array[Float]
  ) {
    var virtualLoss: Boolean = true
  }

  private def expandBatch(root: ZeroTreeNode, k: Int): Unit = {
    val leaves = scala.collection.mutable.ArrayBuffer.empty[PendingLeaf]
    try {
      var i = 0
      while (i < k) {
        val leaf = walkLeaf(root)
        leaf.edges.foreach { case (n, m) => n.recordVisit(m, -1.0) }
        leaves += leaf
        i += 1
      }
      val preds = predictionsFor(leaves.map(_.encoded).toSeq)
      var j = 0
      while (j < leaves.size) {
        val leaf = leaves(j)
        undoVirtualLoss(leaf)
        val child = nodeCreator.createNodeFromPrediction(leaf.newState, preds(j), Some(leaf.move), Some(leaf.node))
        val leafValue = if (useMcPlayout) mcPlayer.valueFromMCPlayout(child) else child.value
        backup(leaf.node, leaf.move, leafValue)
        j += 1
      }
    } catch {
      case e: Throwable =>
        leaves.foreach(undoVirtualLoss)
        throw e
    }
  }

  private def walkLeaf(root: ZeroTreeNode): PendingLeaf = {
    val edges = scala.collection.mutable.ListBuffer.empty[(ZeroTreeNode, Move)]
    var node = root
    var nextMove = selectBranch(node)
    while (node.hasChild(nextMove)) {
      edges += ((node, nextMove))
      node = node.getChild(nextMove).get
      nextMove = selectBranch(node)
    }
    edges += ((node, nextMove))
    val newState = node.gameState.applyMove(nextMove)
    new PendingLeaf(node, nextMove, edges.toList, newState, encoder.encode(newState))
  }

  private def undoVirtualLoss(leaf: PendingLeaf): Unit =
    if (leaf.virtualLoss) {
      leaf.edges.foreach { case (n, m) => n.undoVisit(m, -1.0) }
      leaf.virtualLoss = false
    }

  private def predictionsFor(encoded: Seq[Array[Float]]): Array[Prediction] = {
    val shape = encoder.encodeShape
    inference match {
      case Some(service) => service.predictAll(encoded.toArray, shape)
      case None =>
        val rowLen = encoded.head.length
        val flat = new Array[Float](rowLen * encoded.size)
        var offset = 0
        encoded.foreach { row =>
          System.arraycopy(row, 0, flat, offset, rowLen)
          offset += rowLen
        }
        model.predictBatch(flat, shape.updated(0, encoded.size))
    }
  }

  private def backup(start: ZeroTreeNode, firstMove: Move, leafValue: Double): Unit = {
    var node: Option[ZeroTreeNode] = Some(start)
    var move: Option[Move] = Some(firstMove)
    var value = -leafValue
    while (node.isDefined && move.isDefined) {
      node.get.recordVisit(move.get, value)
      move = node.get.lastMove
      node = node.get.parent
      value = -value
    }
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

  private[agents] def selectValidNextMove(validMoves: Seq[Move], root: ZeroTreeNode, ply: Int): Move =
    if (validMoves.isEmpty) Move.Pass
    else if (ply < temperatureMoves && temperature > 1e-12) {
      val weights = validMoves.map { m =>
        math.pow(math.max(root.visitCount(m).toDouble, 0.0), 1.0 / temperature)
      }.toArray
      val idx = ProbabilityDistribution(weights, rand).selectRandomIdx()
      validMoves(idx)
    } else {
      argMaxRandomTies(validMoves, m => root.visitCount(m).toDouble)
    }

  def selectBranch(node: ZeroTreeNode): Move = {
    val totalCount = node.totalVisitCount
    val moves = selectableMoves(node.gameState, node.moves)

    def scoreBranch(move: Move): Double = {
      val q = node.expectedValue(move)
      val p = node.prior(move)
      val n = node.visitCount(move)
      q + this.c * p * Math.sqrt(totalCount.doubleValue()) / (n + 1)
    }

    if (moves.isEmpty) Move.Pass
    else argMaxRandomTies(moves, scoreBranch)
  }

  /**
    * Pick an item with maximal score; break exact ties uniformly with [[rand]].
    * Avoids encode-index bias from `maxBy (score, encodeMove)`.
    */
  private[agents] def argMaxRandomTies[A](items: Seq[A], score: A => Double): A = {
    var best = Double.NegativeInfinity
    val tied = scala.collection.mutable.ArrayBuffer.empty[A]
    for (a <- items) {
      val s = score(a)
      if (s > best) {
        best = s
        tied.clear()
        tied += a
      } else if (s == best) {
        tied += a
      }
    }
    val idx = rand.nextInt(tied.size)
    tied(idx)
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

  /** Number of moves already played (root ply = 0). */
  def plyCount(gameState: GameState): Int = {
    var n = 0
    var prev = gameState.previousState
    while (prev.isDefined) {
      n += 1
      prev = prev.get.previousState
    }
    n
  }

  /**
    * Self-play: Dirichlet + temperature. Pass allowed only after half the board has been
    * “touched” in ply count — blocks opening Pass–Pass without forcing full-board dame filling
    * (which makes training / tests extremely slow).
    */
  def forSelfPlay(
      model: PolicyValueModel,
      encoder: ZeroEncoder,
      roundsPerMove: Int,
      rand: Random = new Random(),
      c: Double = 2.0,
      useMcPlayout: Boolean = false,
      evalBatchSize: Int = 1,
      inference: Option[InferenceService] = None
  ): ZeroAgent =
    new ZeroAgent(
      model = model,
      encoder = encoder,
      roundsPerMove = roundsPerMove,
      c = c,
      rand = rand,
      useMcPlayout = useMcPlayout,
      evalBatchSize = evalBatchSize,
      inference = inference,
      dirichletEpsilon = 0.25,
      dirichletAlpha = 10.0 / encoder.numMoves,
      temperatureMoves = encoder.boardSize,
      temperature = 1.0,
      passOnlyIfNoLegalPlay = false,
      minPlyBeforePass = math.max(encoder.boardSize, encoder.numberOfPoints / 2)
    )

  /**
    * Eval / GTP / human play: no Dirichlet/temperature; never Pass while a stone play is legal
    * so a Pass-heavy net cannot resign the midgame.
    */
  def forEval(
      model: PolicyValueModel,
      encoder: ZeroEncoder,
      roundsPerMove: Int,
      rand: Random = new Random(),
      c: Double = 2.0,
      useMcPlayout: Boolean = false,
      evalBatchSize: Int = 1,
      inference: Option[InferenceService] = None
  ): ZeroAgent =
    new ZeroAgent(
      model = model,
      encoder = encoder,
      roundsPerMove = roundsPerMove,
      c = c,
      rand = rand,
      useMcPlayout = useMcPlayout,
      passOnlyIfNoLegalPlay = true,
      evalBatchSize = evalBatchSize,
      inference = inference
    )
}
