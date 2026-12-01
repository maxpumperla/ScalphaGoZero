package org.deeplearning4j.scalphagozero.app.config

/** CLI / overnight-script settings for one self-play training chunk. */
final case class TrainConfig(
    boardSize: Int = 9,
    blocks: Int = 3,
    roundsPerMove: Int = 50,
    episodes: Int = 10,
    batchSize: Int = 5,
    evalBatchSize: Int = 8,
    parallelGames: Int = 4,
    modelPath: String = "models/model_size_9_layers_3_trained.storch",
    seedModelPath: String = "models/model_size_9_layers_3.storch",
    seed: Long = 1L
)
