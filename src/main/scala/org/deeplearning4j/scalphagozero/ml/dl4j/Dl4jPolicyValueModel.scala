package org.deeplearning4j.scalphagozero.ml.dl4j

import java.io.File
import java.nio.file.Path

import org.deeplearning4j.nn.conf.CacheMode
import org.deeplearning4j.nn.graph.ComputationGraph
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction, TrainingBatch }
import org.deeplearning4j.scalphagozero.models.DualResnetModel
import org.nd4j.linalg.factory.Nd4j

/**
  * DL4J adapter: keeps ZIP `.model` checkpoints working while the rest of the app
  * speaks only [[PolicyValueModel]].
  */
final class Dl4jPolicyValueModel(val graph: ComputationGraph) extends PolicyValueModel {

  override def predict(state: Array[Float], shape: Array[Int]): Prediction = {
    val input = Nd4j.create(state, shape, 'c')
    val outputs = graph.output(input)
    val policy = outputs(0).toDoubleVector
    val value = outputs(1).getDouble(0L, 0L)
    Prediction(policy, value)
  }

  override def fit(batch: TrainingBatch): Unit = {
    val states = Nd4j.create(batch.states, batch.stateShape, 'c')
    val n = batch.stateShape(0)
    val numMoves = batch.policyTarget.length / n
    val policy = Nd4j.create(batch.policyTarget, Array(n, numMoves), 'c')
    val value = Nd4j.create(batch.valueTarget, Array(n, 1), 'c')
    graph.fit(Array(states), Array(policy, value))
  }

  override def save(path: Path): Unit =
    graph.save(path.toFile, true)
}

object Dl4jPolicyValueModel {

  def create(blocks: Int, planes: Int, boardSize: Int): Dl4jPolicyValueModel =
    new Dl4jPolicyValueModel(DualResnetModel(blocks, planes, boardSize))

  def load(path: Path): Dl4jPolicyValueModel = {
    val graph = ComputationGraph.load(path.toFile, true)
    graph.setCacheMode(CacheMode.HOST)
    new Dl4jPolicyValueModel(graph)
  }

  def load(file: File): Dl4jPolicyValueModel = load(file.toPath)
}
