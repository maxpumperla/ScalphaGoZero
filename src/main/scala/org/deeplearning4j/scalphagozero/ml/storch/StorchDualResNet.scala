package org.deeplearning4j.scalphagozero.ml.storch

import org.deeplearning4j.scalphagozero.ml.PolicyValueModel

/** Factory hook used by [[StorchPolicyValueModel]]. */
object StorchDualResNet {
  def tryCreate(blocks: Int, planes: Int, boardSize: Int): Option[PolicyValueModel] =
    StorchPolicyValueModel.tryCreate(blocks, planes, boardSize)
}
