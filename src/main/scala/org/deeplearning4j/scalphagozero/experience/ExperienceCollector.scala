package org.deeplearning4j.scalphagozero.experience

/**
  * Abstract base class for collecting experience data for
  * reinforcement learning
  *
  * @author Max Pumperla
  */
abstract class ExperienceCollector {

  def beginEpisode(): Unit

  /**
    * @param state       encoded game state (flat NCHW floats for one position)
    * @param visitCounts visit counts for each move index
    */
  def recordDecision(state: Array[Float], visitCounts: Array[Float]): Unit

  /**
    * @param reward scalar episode reward for the collecting player (±1)
    */
  def completeEpisode(reward: Float): Unit
}
