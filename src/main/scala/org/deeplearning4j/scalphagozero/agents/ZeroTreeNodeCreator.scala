package org.deeplearning4j.scalphagozero.agents

import org.deeplearning4j.scalphagozero.board.{ GameState, Move }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction }

/**
  * Creates a MCTS node using the model to calculate priors and default value
  *
  * @param model   policy/value network
  * @param encoder ZeroEncoder instance to feed data into the model
  */
class ZeroTreeNodeCreator(val model: PolicyValueModel, val encoder: ZeroEncoder) {

  /**
    * Create a new ZeroTreeNode from the current game state
    * and use the model predictions to initialize the movePriors.
    */
  def createNode(gameState: GameState, move: Option[Move] = None, parent: Option[ZeroTreeNode] = None): ZeroTreeNode = {
    val stateTensor = encoder.encode(gameState)
    val prediction = model.predict(stateTensor, encoder.encodeShape)
    createNodeFromPrediction(gameState, prediction, move, parent)
  }

  /** Build a node from a prediction that was already computed. */
  def createNodeFromPrediction(
      gameState: GameState,
      prediction: Prediction,
      move: Option[Move] = None,
      parent: Option[ZeroTreeNode] = None
  ): ZeroTreeNode = {
    val priors = prediction.policy
    if (priors.exists(p => p.isNaN)) {
      throw new IllegalArgumentException("One of the priors was NaN: " + priors.mkString(", "))
    }
    val value = prediction.value

    var movePriors: Map[Move, Double] = Map[Move, Double]()
    for (i <- priors.indices) {
      val m = encoder.decodeMoveIndex(i)
      val prior = priors(i)
      movePriors += (m -> prior)
    }

    val newNode = new ZeroTreeNode(gameState, value, movePriors, parent, move)
    if (parent.isDefined && move.isDefined) {
      parent.get.addChild(move.get, newNode)
    }
    newNode
  }
}
