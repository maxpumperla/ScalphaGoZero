package org.deeplearning4j.scalphagozero.app.config

/** Parses `train` CLI flags into a [[TrainConfig]]. */
object TrainConfigParser {

  def parse(args: Array[String]): TrainConfig = {
    var config = TrainConfig()
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--board-size" =>
          require(i + 1 < args.length, "--board-size requires a value")
          config = config.copy(boardSize = args(i + 1).toInt); i += 2
        case "--blocks" =>
          require(i + 1 < args.length, "--blocks requires a value")
          config = config.copy(blocks = args(i + 1).toInt); i += 2
        case "--rounds" =>
          require(i + 1 < args.length, "--rounds requires a value")
          config = config.copy(roundsPerMove = args(i + 1).toInt); i += 2
        case "--episodes" =>
          require(i + 1 < args.length, "--episodes requires a value")
          config = config.copy(episodes = args(i + 1).toInt); i += 2
        case "--batch" =>
          require(i + 1 < args.length, "--batch requires a value")
          config = config.copy(batchSize = args(i + 1).toInt); i += 2
        case "--eval-batch" =>
          require(i + 1 < args.length, "--eval-batch requires a value")
          config = config.copy(evalBatchSize = args(i + 1).toInt); i += 2
        case "--parallel-games" =>
          require(i + 1 < args.length, "--parallel-games requires a value")
          config = config.copy(parallelGames = args(i + 1).toInt); i += 2
        case "--model" =>
          require(i + 1 < args.length, "--model requires a path")
          config = config.copy(modelPath = args(i + 1)); i += 2
        case "--seed-model" =>
          require(i + 1 < args.length, "--seed-model requires a path")
          config = config.copy(seedModelPath = args(i + 1)); i += 2
        case "--seed" =>
          require(i + 1 < args.length, "--seed requires a value")
          config = config.copy(seed = args(i + 1).toLong); i += 2
        case other =>
          throw new IllegalArgumentException(s"Unknown train argument: $other")
      }
    }
    config
  }
}
