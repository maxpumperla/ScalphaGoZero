package org.deeplearning4j.scalphagozero.app.config

/** Parses `eval` CLI flags into an [[EvalConfig]]. */
object EvalConfigParser {

  def parse(args: Array[String]): EvalConfig = {
    var config = EvalConfig()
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
        case "--games" =>
          require(i + 1 < args.length, "--games requires a value")
          config = config.copy(games = args(i + 1).toInt); i += 2
        case "--challenger" =>
          require(i + 1 < args.length, "--challenger requires a path")
          config = config.copy(challengerPath = args(i + 1)); i += 2
        case "--opponent" =>
          require(i + 1 < args.length, "--opponent requires a path")
          config = config.copy(opponentPath = args(i + 1)); i += 2
        case "--seed" =>
          require(i + 1 < args.length, "--seed requires a value")
          config = config.copy(seed = args(i + 1).toLong); i += 2
        case other =>
          throw new IllegalArgumentException(s"Unknown eval argument: $other")
      }
    }
    config
  }
}
