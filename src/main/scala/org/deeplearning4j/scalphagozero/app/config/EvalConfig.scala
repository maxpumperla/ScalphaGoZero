package org.deeplearning4j.scalphagozero.app.config

/** CLI settings for frozen challenger-vs-opponent strength eval. */
final case class EvalConfig(
    boardSize: Int = 9,
    blocks: Int = 3,
    roundsPerMove: Int = 50,
    games: Int = 20,
    challengerPath: String = "models/model_size_9_layers_3_trained.storch",
    opponentPath: String = "models/model_size_9_layers_3.storch",
    seed: Long = 1L
)
