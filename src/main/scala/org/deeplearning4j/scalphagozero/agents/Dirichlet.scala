package org.deeplearning4j.scalphagozero.agents

import scala.util.Random

/** Dirichlet sampling for AGZ root exploration noise. */
object Dirichlet {

  /**
    * Sample Dir(α,…,α) of length `n` (symmetric). Uses Gamma(α,1) draws then normalize.
    */
  def sample(alpha: Double, n: Int, rnd: Random): Array[Double] = {
    require(n > 0, "Dirichlet length must be positive")
    require(alpha > 0, "Dirichlet alpha must be positive")
    val raw = Array.fill(n)(sampleGamma(alpha, rnd))
    val s = raw.sum
    if (s == 0.0) Array.fill(n)(1.0 / n) else raw.map(_ / s)
  }

  /** Marsaglia–Tsang for α ≥ 1; boost for α < 1. */
  private def sampleGamma(alpha: Double, rnd: Random): Double =
    if (alpha < 1.0) {
      val u = math.max(rnd.nextDouble(), Double.MinPositiveValue)
      sampleGamma(alpha + 1.0, rnd) * math.pow(u, 1.0 / alpha)
    } else {
      val d = alpha - 1.0 / 3.0
      val c = 1.0 / math.sqrt(9.0 * d)
      var done = false
      var result = 0.0
      while (!done) {
        var x = 0.0
        var v = 0.0
        var acceptOuter = false
        while (!acceptOuter) {
          x = rnd.nextGaussian()
          v = 1.0 + c * x
          if (v > 0) acceptOuter = true
        }
        v = v * v * v
        val u = rnd.nextDouble()
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) {
          result = d * v
          done = true
        } else if (math.log(u) < 0.5 * x * x + d * (1.0 - v + math.log(v))) {
          result = d * v
          done = true
        }
      }
      result
    }
}
