package org.deeplearning4j.scalphagozero.benchmark

/**
  * Fixed benchmark configurations for repeatable baselines.
  *
  * Official modernization baselines:
  *  - A (fast): smaller playout/episode budget for frequent comparison
  *  - B (heavier): closer to historical 5x5 self-play load
  *  - smoke: tiny run to validate the harness
  */
final case class BenchmarkConfig(
    name: String,
    boardSize: Int,
    residualBlocks: Int,
    roundsPerMove: Int,
    episodes: Int,
    batchSize: Int,
    evalGames: Int,
    evalRoundsPerMove: Int,
    seed: Long,
    loadPretrained: Boolean,
    pretrainedModelPath: String,
    /** ML backend name: storch (default) or dl4j (removed from classpath). */
    mlBackend: String = "storch",
    evalBatchSize: Int = 8,
    parallelGames: Int = 4
)

object BenchmarkConfig {

  val MODELS_PATH = "models/"
  val DEFAULT_PRETRAINED_5x5 = s"${MODELS_PATH}model_size_5_layers_2.storch"

  val A: BenchmarkConfig = BenchmarkConfig(
    name = "A",
    boardSize = 5,
    residualBlocks = 2,
    roundsPerMove = 50,
    episodes = 20,
    batchSize = 5,
    evalGames = 10,
    evalRoundsPerMove = 25,
    seed = 1L,
    loadPretrained = false,
    pretrainedModelPath = DEFAULT_PRETRAINED_5x5,
    mlBackend = "storch"
  )

  val B: BenchmarkConfig = BenchmarkConfig(
    name = "B",
    boardSize = 5,
    residualBlocks = 2,
    roundsPerMove = 100,
    episodes = 50,
    batchSize = 5,
    evalGames = 10,
    evalRoundsPerMove = 50,
    seed = 1L,
    loadPretrained = false,
    pretrainedModelPath = DEFAULT_PRETRAINED_5x5,
    mlBackend = "storch"
  )

  val Smoke: BenchmarkConfig = BenchmarkConfig(
    name = "smoke",
    boardSize = 5,
    residualBlocks = 2,
    roundsPerMove = 5,
    episodes = 2,
    batchSize = 2,
    evalGames = 2,
    evalRoundsPerMove = 5,
    seed = 1L,
    loadPretrained = false,
    pretrainedModelPath = DEFAULT_PRETRAINED_5x5,
    mlBackend = "storch"
  )

  def byName(name: String): BenchmarkConfig =
    name.toLowerCase match {
      case "a"     => A
      case "b"     => B
      case "smoke" => Smoke
      case other =>
        throw new IllegalArgumentException(
          s"Unknown benchmark config '$other'. Use A, B, or smoke."
        )
    }
}
