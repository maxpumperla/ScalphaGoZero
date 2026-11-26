package org.deeplearning4j.scalphagozero.app

/** Timing results from a Trainer run (milliseconds). */
final case class TrainingStats(
    simulationTimeMs: Long,
    trainingTimeMs: Long,
    numEpisodes: Int,
    batchSize: Int
) {
  def totalTimeMs: Long = simulationTimeMs + trainingTimeMs
  def secondsPerEpisode: Double =
    if (numEpisodes == 0) 0.0 else simulationTimeMs.toDouble / numEpisodes / 1000.0
  def secondsTrainingPerBatch: Double = {
    val numBatches = math.max(1, (numEpisodes + batchSize - 1) / batchSize)
    trainingTimeMs.toDouble / numBatches / 1000.0
  }
}
