package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Path

/**
  * Backend-neutral policy/value network used by MCTS and self-play training.
  * Implementations (DL4J, Storch, future DJL) convert to/from native tensors at the edge.
  */
trait PolicyValueModel {

  /** Inference for one encoded state. `shape` is typically `(1, C, H, W)`. */
  def predict(state: Array[Float], shape: Array[Int]): Prediction

  /** Supervised update from a self-play batch (π targets + value targets). */
  def fit(batch: TrainingBatch): Unit

  def save(path: Path): Unit
}
