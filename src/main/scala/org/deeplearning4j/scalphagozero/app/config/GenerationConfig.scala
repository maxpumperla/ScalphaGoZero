package org.deeplearning4j.scalphagozero.app.config

final case class GenerationConfig(
    parentPath: String = "models/model_size_9_layers_3.storch",
    candidatePath: String = "models/model_size_9_layers_3_candidate.storch",
    boardSize: Int = 9,
    blocks: Int = 3,
    roundsPerMove: Int = 100,
    games: Int = 256,
    parallelGames: Int = 8,
    evalBatchSize: Int = 16,
    minibatch: Int = 512,
    steps: Int = 100,
    learningRate: Double = 0.001,
    seed: Long = 1L
)