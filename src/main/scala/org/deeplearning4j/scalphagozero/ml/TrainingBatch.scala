package org.deeplearning4j.scalphagozero.ml

/**
  * Backend-neutral supervised batch from self-play.
  *
  * @param states        row-major NCHW floats, length `product(stateShape)`
  * @param stateShape    typically `Array(N, C, H, W)`
  * @param policyTarget  visit-normalized π targets, length `N * numMoves`
  * @param valueTarget   outcome targets (±1 or equivalent), length `N`
  */
final case class TrainingBatch(
    states: Array[Float],
    stateShape: Array[Int],
    policyTarget: Array[Float],
    valueTarget: Array[Float]
)
