package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.ml.dl4j.Dl4jPolicyValueModel

/**
  * Factory for [[PolicyValueModel]] backends.
  * DJL is intentionally omitted — add a case when an adapter exists.
  */
object PolicyValueModels {

  def create(backend: MlBackend, blocks: Int, planes: Int, boardSize: Int): PolicyValueModel =
    backend match {
      case MlBackend.Dl4j => Dl4jPolicyValueModel.create(blocks, planes, boardSize)
      case MlBackend.Storch =>
        org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel.create(blocks, planes, boardSize)
    }

  def load(backend: MlBackend, path: Path): PolicyValueModel =
    backend match {
      case MlBackend.Dl4j => Dl4jPolicyValueModel.load(path)
      case MlBackend.Storch =>
        org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel.load(path)
    }
}
