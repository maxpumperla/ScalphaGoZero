package org.deeplearning4j.scalphagozero.experience

import org.deeplearning4j.scalphagozero.ml.TrainingBatch

/** Visit counts become a probability target. No LibTorch. */
object ExperienceTargets {

  def toBatch(experience: ZeroExperienceBuffer): TrainingBatch = {
    val numExamples = experience.numExamples
    val numMoves = experience.visitShape(1)
    val policyTarget = new Array[Float](numExamples * numMoves)
    var i = 0
    while (i < numExamples) {
      var sum = 0f
      val base = i * numMoves
      var j = 0
      while (j < numMoves) {
        sum += experience.visitCounts(base + j)
        j += 1
      }
      val denom = if (sum == 0f) 1f else sum
      j = 0
      while (j < numMoves) {
        policyTarget(base + j) = experience.visitCounts(base + j) / denom
        j += 1
      }
      i += 1
    }
    TrainingBatch(
      states = experience.states,
      stateShape = experience.stateShape,
      policyTarget = policyTarget,
      valueTarget = experience.rewards
    )
  }
}