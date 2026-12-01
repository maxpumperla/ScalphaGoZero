package org.deeplearning4j.scalphagozero.experience

import scala.collection.mutable.ListBuffer

/**
  * Experience collector for AlphaGo Zero games. Collects encoded game states,
  * visit counts and rewards as backend-neutral float arrays.
  *
  * @author Max Pumperla
  */
class ZeroExperienceCollector extends ExperienceCollector {

  val states: ListBuffer[Array[Float]] = ListBuffer.empty
  val visitCounts: ListBuffer[Array[Float]] = ListBuffer.empty
  val rewards: ListBuffer[Float] = ListBuffer.empty

  private val currentEpisodeStates: ListBuffer[Array[Float]] = ListBuffer.empty
  private val currentEpisodeVisitCounts: ListBuffer[Array[Float]] = ListBuffer.empty

  def clearAllBuffers(): Unit = {
    states.clear()
    visitCounts.clear()
    rewards.clear()
    clearEpisodeBuffers()
  }

  private def clearEpisodeBuffers(): Unit = {
    currentEpisodeStates.clear()
    currentEpisodeVisitCounts.clear()
  }

  override def beginEpisode(): Unit = clearEpisodeBuffers()

  /** Drop in-flight decisions without committing rewards (e.g. trivial opening Pass–Pass). */
  def abandonEpisode(): Unit = clearEpisodeBuffers()

  override def recordDecision(state: Array[Float], visitCounts: Array[Float]): Unit = {
    currentEpisodeStates += state
    currentEpisodeVisitCounts += visitCounts
    ()
  }

  override def completeEpisode(reward: Float): Unit = {
    states ++= currentEpisodeStates
    visitCounts ++= currentEpisodeVisitCounts
    for (_ <- 1 to currentEpisodeStates.size)
      rewards += reward

    clearEpisodeBuffers()
  }
}
