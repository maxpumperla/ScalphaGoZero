package org.deeplearning4j.scalphagozero.ml.storch

import org.deeplearning4j.scalphagozero.ml.PolicyValueModel

/**
  * Optional Storch Dual-ResNet construction.
  *
  * Storch (`dev.storch` + JavaCPP LibTorch 1.5.10) is not on the default classpath yet:
  * DL4J/ND4J pins JavaCPP OpenBLAS **1.5.8**, while Storch's published natives use **1.5.10**.
  * Mixing those lines in one JVM is unsafe. Enable Storch via a dedicated subproject / profile
  * once DL4J is dropped or JavaCPP lines are unified — see `docs/ml-backend-decision.md`.
  *
  * Intended shape when enabled:
  *  - input `(N, planes, S, S)`
  *  - residual tower of `blocks` conv-BN-ReLU residual units
  *  - policy head → `S*S+1` logits
  *  - value head → sigmoid scalar
  */
object StorchDualResNet {

  def tryCreate(blocks: Int, planes: Int, boardSize: Int): Option[PolicyValueModel] = {
    val _ = (blocks, planes, boardSize)
    None
  }
}
