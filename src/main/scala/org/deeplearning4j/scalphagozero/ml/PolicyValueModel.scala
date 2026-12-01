package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Path

/**
  * Backend-neutral policy/value network used by MCTS and self-play training.
  * Implementations (DL4J, Storch, future DJL) convert to/from native tensors at the edge.
  */
trait PolicyValueModel {

  /** Inference for one encoded state. `shape` is typically `(1, C, H, W)`. */
  def predict(state: Array[Float], shape: Array[Int]): Prediction

  /**
    * Inference for `shape(0)` rows packed in `states`.
    * The default slices rows and calls [[predict]]. Backends override with one forward.
    */
  def predictBatch(states: Array[Float], shape: Array[Int]): Array[Prediction] = {
    val n = shape(0)
    require(n > 0, "predictBatch needs at least one row")
    val row = states.length / n
    Array.tabulate(n) { i =>
      predict(states.slice(i * row, (i + 1) * row), shape.updated(0, 1))
    }
  }

  /** `cpu` or `cuda`. CPU backends stay `cpu`. */
  def deviceName: String = "cpu"

  /** Supervised update from a self-play batch (π targets + value targets). */
  def fit(batch: TrainingBatch): Unit

  def save(path: Path): Unit
}
