package org.deeplearning4j.scalphagozero.app.config

/** Parses `generate` CLI flags into a [[GenerationConfig]]. */
object GenerationConfigParser {

  def parse(args: Array[String]): GenerationConfig = {
    var config = GenerationConfig()
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--parent" =>
          require(i + 1 < args.length, "--parent requires a path")
          config = config.copy(parentPath = args(i + 1)); i += 2
        case "--candidate" =>
          require(i + 1 < args.length, "--candidate requires a path")
          config = config.copy(candidatePath = args(i + 1)); i += 2
        case "--board-size" =>
          require(i + 1 < args.length, "--board-size requires a value")
          config = config.copy(boardSize = args(i + 1).toInt); i += 2
        case "--blocks" =>
          require(i + 1 < args.length, "--blocks requires a value")
          config = config.copy(blocks = args(i + 1).toInt); i += 2
        case "--rounds" =>
          require(i + 1 < args.length, "--rounds requires a value")
          config = config.copy(roundsPerMove = args(i + 1).toInt); i += 2
        case "--games" =>
          require(i + 1 < args.length, "--games requires a value")
          config = config.copy(games = args(i + 1).toInt); i += 2
        case "--parallel-games" =>
          require(i + 1 < args.length, "--parallel-games requires a value")
          config = config.copy(parallelGames = args(i + 1).toInt); i += 2
        case "--eval-batch" =>
          require(i + 1 < args.length, "--eval-batch requires a value")
          config = config.copy(evalBatchSize = args(i + 1).toInt); i += 2
        case "--minibatch" =>
          require(i + 1 < args.length, "--minibatch requires a value")
          config = config.copy(minibatch = args(i + 1).toInt); i += 2
        case "--steps" =>
          require(i + 1 < args.length, "--steps requires a value")
          config = config.copy(steps = args(i + 1).toInt); i += 2
        case "--lr" =>
          require(i + 1 < args.length, "--lr requires a value")
          config = config.copy(learningRate = args(i + 1).toDouble); i += 2
        case "--seed" =>
          require(i + 1 < args.length, "--seed requires a value")
          config = config.copy(seed = args(i + 1).toLong); i += 2
        case other =>
          require(false, s"unknown flag $other")
      }
    }
    require(config.games > 0, "games must be positive")
    require(config.steps > 0, "steps must be positive")
    require(config.minibatch > 0, "minibatch must be positive")
    require(config.learningRate > 0, "lr must be positive")
    require(
      config.parentPath != config.candidatePath,
      s"candidate must not overwrite parent (${config.parentPath})"
    )
    config
  }
}