package org.deeplearning4j.scalphagozero.ml

import java.util.Arrays

/** Row slice of a packed NCHW [[TrainingBatch]]. Does not touch LibTorch. */
object BatchSlicer {

  def slice(batch: TrainingBatch, offset: Int, count: Int): TrainingBatch = {
    val n = batch.stateShape(0)
    require(offset >= 0 && offset < n, s"offset $offset out of range for n=$n")
    require(count > 0, "count must be positive")
    val take = math.min(count, n - offset)
    require(take > 0, "empty slice")
    val chw = batch.states.length / n
    val moves = batch.policyTarget.length / n
    val states = Arrays.copyOfRange(batch.states, offset * chw, (offset + take) * chw)
    val policy = Arrays.copyOfRange(batch.policyTarget, offset * moves, (offset + take) * moves)
    val value = Arrays.copyOfRange(batch.valueTarget, offset, offset + take)
    TrainingBatch(states, batch.stateShape.updated(0, take), policy, value)
  }
}