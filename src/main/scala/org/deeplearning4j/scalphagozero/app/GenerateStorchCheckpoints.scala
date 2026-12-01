package org.deeplearning4j.scalphagozero.app

import java.nio.file.{Files, Path}

import org.deeplearning4j.scalphagozero.ml.storch.StorchPolicyValueModel

/**
  * One-shot helper to write fresh Dual-ResNet `.storch` checkpoints used by Demo/GTP/benchmarks/tests.
  *
  * {{{
  * sbt "runMain org.deeplearning4j.scalphagozero.app.GenerateStorchCheckpoints"
  * }}}
  */
object GenerateStorchCheckpoints {

  private final case class Spec(path: String, boardSize: Int, blocks: Int, planes: Int = 11)

  private val specs = Seq(
    Spec("models/model_size_5_layers_2.storch", boardSize = 5, blocks = 2),
    Spec("models/model_size_9_layers_3.storch", boardSize = 9, blocks = 3),
    Spec(
      "src/test/resources/org/deeplearning4j/scalphagozero/model_size_5_layers_2_test.storch",
      boardSize = 5,
      blocks = 2
    )
  )

  def main(args: Array[String]): Unit = {
    specs.foreach { s =>
      val path = Path.of(s.path)
      Files.createDirectories(path.getParent)
      val model = StorchPolicyValueModel.create(s.blocks, s.planes, s.boardSize)
      model.save(path)
      println(s"Wrote ${path.toAbsolutePath} (${Files.size(path)} bytes)")
    }
  }
}
