package org.deeplearning4j.scalphagozero.util

import java.text.DecimalFormat

import scala.annotation.unused

/**
  * Lightweight sizing helper. Clouseau (Scala 2-only javaagent) was removed in Phase 4;
  * report JVM heap usage as a coarse diagnostic instead of deep object graphs.
  */
object ObjectSizer {

  private val FORMATTER = new DecimalFormat("###,###")

  /** @return approximate JVM heap used (not a deep object size) */
  def getSizeKB(@unused o: Object): String = {
    val usedKb = (Runtime.getRuntime.totalMemory() - Runtime.getRuntime.freeMemory()) / 1000
    FORMATTER.format(usedKb) + " KB heap"
  }
}
