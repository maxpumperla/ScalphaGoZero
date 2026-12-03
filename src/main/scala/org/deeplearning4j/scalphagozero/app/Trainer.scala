package org.deeplearning4j.scalphagozero.app

import java.util.concurrent.ConcurrentLinkedQueue

import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.experience.{ZeroExperienceBuffer, ZeroExperienceCollector}
import org.deeplearning4j.scalphagozero.ml.InferenceService
import org.deeplearning4j.scalphagozero.simulation.ZeroSimulator
/**
  * Run a bunch of simulations/episodes in batches, and train the model for black using what is learned from self-play.
  * @param batchSize the number of games to run before updating the model with that new knowledge.
  * @author Barry Becker
  * @author Max Pumperla
  */
case class Trainer(batchSize: Int = Trainer.DEFAULT_BATCH_SIZE) {

  /**
    * Play game simulations in batches, and train the black model incrementally after each batch.
    *
    * @param progress if true (or [[verbose]]), print a one-line heartbeat per episode (flushed)
    * @param afterBatch called after each successful weight update (e.g. checkpoint save)
    */
  def runSimulationsAndTrain(
      episodes: Int,
      makeAgents: Int => (ZeroAgent, ZeroAgent),
      parallelGames: Int = 1,
      inference: Option[InferenceService] = None,
      verbose: Boolean = true,
      progress: Boolean = false,
      afterBatch: Int => Unit = _ => ()
  ): TrainingStats = {
    require(parallelGames > 0, "parallelGames must be positive")
    var simulationTime: Long = 0
    var trainingTime: Long = 0
    var finished = 0
    var nextFitAt = batchSize
    val pending = scala.collection.mutable.ArrayBuffer.empty[(ZeroAgent, ZeroAgent)]

    try {
      var nextGame = 0
      while (nextGame < episodes) {
        val wave = math.min(parallelGames, episodes - nextGame)
        val agents = (0 until wave).map { j =>
          val index = nextGame + j
          if (verbose || progress) {
            println(s"episode ${index + 1}/$episodes")
            System.out.flush()
          }
          makeAgents(index)
        }
        val startSim = System.currentTimeMillis()
        playWave(agents, verbose)
        simulationTime += System.currentTimeMillis() - startSim
        pending ++= agents
        finished += wave
        nextGame += wave
        if (finished >= nextFitAt) {
          trainingTime += fitPending(pending, verbose, afterBatch, finished)
          nextFitAt = Trainer.nextFitThreshold(finished, batchSize)
        }
      }
      if (pending.nonEmpty)
        trainingTime += fitPending(pending, verbose, afterBatch, finished)
    } finally inference.foreach(_.close())

    val stats = TrainingStats(simulationTime, trainingTime, episodes, batchSize)
    if (verbose) printPerformance(stats)
    stats
  }

  def collectEpisodes(
      episodes: Int,
      makeAgents: Int => (ZeroAgent, ZeroAgent),
      parallelGames: Int,
      inference: Option[InferenceService],
      progress: Boolean
  ): List[ZeroExperienceCollector] = {
    require(parallelGames > 0, "parallelGames must be positive")
    val collectors = scala.collection.mutable.ListBuffer.empty[ZeroExperienceCollector]
    try {
      var nextGame = 0
      while (nextGame < episodes) {
        val wave = math.min(parallelGames, episodes - nextGame)
        val agents = (0 until wave).map { j =>
          val index = nextGame + j
          if (progress) {
            println(s"episode ${index + 1}/$episodes")
            System.out.flush()
          }
          makeAgents(index)
        }
        playWave(agents, verbose = false)
        agents.foreach { case (black, white) =>
          val bc = black.retrieveAndClearCollector()
          val wc = white.retrieveAndClearCollector()
          if (bc.states.nonEmpty) collectors += bc
          if (wc.states.nonEmpty) collectors += wc
        }
        nextGame += wave
      }
    } finally inference.foreach(_.close())
    collectors.toList
  }

  private def playWave(agents: Seq[(ZeroAgent, ZeroAgent)], verbose: Boolean): Unit = {
    val errors = new ConcurrentLinkedQueue[Throwable]()
    val threads = agents.map { case (black, white) =>
      val t = new Thread(() => {
        try ZeroSimulator.simulateLearningGame(black, white, verbose = verbose)
        catch { case e: Throwable => val _ = errors.add(e) }
      })
      t.start()
      t
    }
    threads.foreach(_.join())
    if (!errors.isEmpty) {
      pendingClear(agents)
      throw errors.peek()
    }
  }

  private def pendingClear(agents: Seq[(ZeroAgent, ZeroAgent)]): Unit =
    agents.foreach { case (black, white) =>
      black.collector.clearAllBuffers()
      white.collector.clearAllBuffers()
    }

  /** @return milliseconds spent in fit, or 0 when there is nothing to learn */
  private def fitPending(
      pending: scala.collection.mutable.ArrayBuffer[(ZeroAgent, ZeroAgent)],
      verbose: Boolean,
      afterBatch: Int => Unit,
      finished: Int
  ): Long = {
    val startTraining = System.currentTimeMillis()
    val agents = pending.flatMap { case (b, w) => Seq(b, w) }.distinct
    val collectors = agents.map(_.retrieveAndClearCollector()).filter(_.states.nonEmpty).toList
    pending.clear()
    if (collectors.isEmpty) return 0L
    if (verbose) println(">>> Now combining experience from self-play.")
    val enc = agents.head.encoder
    val experience = ZeroExperienceBuffer.combineExperience(
      collectors,
      stateCHWShape = Array(enc.numPlanes, enc.boardSize, enc.boardSize)
    )
    if (verbose) println(">>> Now using that experience to train the deep neural net for black.")
    agents.head.train(experience)
    afterBatch(finished)
    System.currentTimeMillis() - startTraining
  }

  /** Print statistics that can be added to /performance/performance-results.csv */
  private def printPerformance(stats: TrainingStats): Unit = {
    println()
    println("Consider entering the following information on a new row in /performance/performance-results.csv")

    println("OS: " + System.getProperty("os.name"))
    println("ProcessorId: " + System.getenv("PROCESSOR_IDENTIFIER"))
    println("ProcessorArch: " + System.getenv("PROCESSOR_ARCHITECTURE"))
    println("Available processors (cores): " + Runtime.getRuntime.availableProcessors)
    println("Total memory available to JVM (mega-bytes): " + Runtime.getRuntime.totalMemory / 1000000)
    println("numEpisodes = " + stats.numEpisodes)
    println("batchSize = " + stats.batchSize)
    println("Time (in seconds) spent running simulations: " + (stats.simulationTimeMs / 1000).toInt)
    println("Time (in seconds) spent running training: " + (stats.trainingTimeMs / 1000).toInt)
    println("Time (in seconds) spent running training per batch: " + stats.secondsTrainingPerBatch)
    if (stats.numEpisodes > 0) {
      println("Average seconds per episode: " + stats.secondsPerEpisode.toInt)
    }
    println()
  }
}

object Trainer {
  val DEFAULT_BATCH_SIZE = 5

  /** Smallest multiple of `batchSize` strictly above `finished`. */
  def nextFitThreshold(finished: Int, batchSize: Int): Int =
    (finished / batchSize + 1) * batchSize
}
