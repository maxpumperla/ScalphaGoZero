package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel

/**
  * Factory for [[PolicyValueModel]] backends.
  * Storch is the production default (Phase 6 migration). DL4J remains an enum value for
  * CLI compatibility but is no longer on the classpath.
  */
object PolicyValueModels {

  def create(backend: MlBackend, blocks: Int, planes: Int, boardSize: Int): PolicyValueModel =
    backend match {
      case MlBackend.Storch => StorchPolicyValueModel.create(blocks, planes, boardSize)
      case MlBackend.Dl4j =>
        throw new UnsupportedOperationException(
          "DL4J backend removed from the main classpath (Phase 6 Storch migration). Use --backend storch."
        )
    }

  def load(backend: MlBackend, path: Path): PolicyValueModel =
    backend match {
      case MlBackend.Storch => StorchPolicyValueModel.load(path)
      case MlBackend.Dl4j =>
        throw new UnsupportedOperationException(
          s"DL4J backend removed; cannot load ${path.toAbsolutePath}. Use a .storch checkpoint with --backend storch."
        )
    }
}
