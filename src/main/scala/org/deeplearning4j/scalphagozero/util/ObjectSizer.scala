package org.deeplearning4j.scalphagozero.util

import java.text.DecimalFormat

import clouseau.Calculate

object ObjectSizer {

  private val FORMATTER = new DecimalFormat("###,###")

  /**
    * Approximate deep object size via clouseau.
    * On JDK 16+ strong encapsulation often blocks reflective field access;
    * in that case return a non-fatal placeholder instead of crashing the app.
    */
  def getSizeKB(o: Object): String =
    try FORMATTER.format(Calculate.fullSizeOf(o) / 1000) + " KB"
    catch {
      case _: Exception => "n/a (reflective sizing blocked by JDK modules)"
    }
}
