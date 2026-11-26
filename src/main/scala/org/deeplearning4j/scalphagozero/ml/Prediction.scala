package org.deeplearning4j.scalphagozero.ml

/**
  * Network output for a single position.
  *
  * @param policy move priors over `numMoves` (board points + pass), typically unnormalized or softmaxed by the backend
  * @param value  scalar value estimate (current head uses sigmoid in [0, 1] under DL4J)
  */
final case class Prediction(policy: Array[Double], value: Double)
