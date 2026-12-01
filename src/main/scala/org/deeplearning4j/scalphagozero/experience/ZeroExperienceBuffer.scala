package org.deeplearning4j.scalphagozero.experience

import org.deeplearning4j.scalphagozero.ml.Tensors

/**
  * AlphaGo Zero experience buffer with backend-neutral float tensors.
  *
  * @param states      concatenated NCHW states, shape [[stateShape]]
  * @param stateShape  `(N, C, H, W)`
  * @param visitCounts concatenated visit counts, shape [[visitShape]]
  * @param visitShape  `(N, numMoves)`
  * @param rewards     length `N`
  */
final case class ZeroExperienceBuffer(
    states: Array[Float],
    stateShape: Array[Int],
    visitCounts: Array[Float],
    visitShape: Array[Int],
    rewards: Array[Float]
) {
  def numExamples: Int = stateShape(0)
}

object ZeroExperienceBuffer {

  /**
    * @param stateCHWShape shape of one encoded example without batch: `(C, H, W)`.
    *                      Each collector state array must have length `C*H*W`
    *                      (same as product of encoder.encodeShape which is `(1,C,H,W)`).
    */
  def combineExperience(
      collectors: List[ZeroExperienceCollector],
      stateCHWShape: Array[Int]
  ): ZeroExperienceBuffer = {
    val myStates = collectors.flatMap(_.states)
    val myRewards = collectors.flatMap(_.rewards).toArray
    val myVisitCounts = collectors.flatMap(_.visitCounts)

    require(myStates.nonEmpty, "No experience to combine")
    require(myStates.size == myVisitCounts.size && myStates.size == myRewards.length)
    require(stateCHWShape.length == 3, "stateCHWShape must be (C,H,W)")

    val itemLen = Tensors.product(stateCHWShape)
    myStates.foreach(s => require(s.length == itemLen, s"state length ${s.length} != $itemLen"))

    val visitLen = myVisitCounts.head.length
    myVisitCounts.foreach(v => require(v.length == visitLen))

    val (combinedStates, stateShape) = Tensors.concatBatch(myStates, stateCHWShape)
    val (combinedVisits, visitShape) = Tensors.concatBatch(myVisitCounts, Array(visitLen))

    collectors.foreach(_.clearAllBuffers())

    ZeroExperienceBuffer(combinedStates, stateShape, combinedVisits, visitShape, myRewards)
  }
}
