package org.deeplearning4j.scalphagozero.ml.storch

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction, TrainingBatch }

/**
  * Storch backend placeholder. Replaced with a real Dual-ResNet implementation when
  * LibTorch natives are available; until then create/load fail fast so the default
  * DL4J path stays the supported runtime.
  */
final class StorchPolicyValueModel private () extends PolicyValueModel {
  override def predict(state: Array[Float], shape: Array[Int]): Prediction =
    throw unavailable("predict")

  override def fit(batch: TrainingBatch): Unit =
    throw unavailable("fit")

  override def save(path: Path): Unit =
    throw unavailable("save")

  private def unavailable(op: String): Nothing =
    throw new UnsupportedOperationException(
      s"Storch backend $op is experimental and not initialized. Use MlBackend.Dl4j or see docs/ml-backend-decision.md."
    )
}

object StorchPolicyValueModel {

  private val Msg =
    "Storch backend is experimental. Set up LibTorch natives and implement Dual ResNet, or use --backend dl4j."

  def create(blocks: Int, planes: Int, boardSize: Int): PolicyValueModel =
    tryCreate(blocks, planes, boardSize)

  def load(path: Path): PolicyValueModel =
    throw new UnsupportedOperationException(s"$Msg Cannot load ${path.toAbsolutePath}")

  /** Attempt real Storch init; fall back to clear failure if natives/API unavailable. */
  private def tryCreate(blocks: Int, planes: Int, boardSize: Int): PolicyValueModel =
    StorchDualResNet.tryCreate(blocks, planes, boardSize).getOrElse {
      throw new UnsupportedOperationException(
        s"$Msg create(blocks=$blocks, planes=$planes, boardSize=$boardSize) failed."
      )
    }
}
