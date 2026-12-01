package org.deeplearning4j.scalphagozero.app

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.agents.{ HumanAgent, ZeroAgent }
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.input.Input
import org.deeplearning4j.scalphagozero.ml.{ MlBackend, PolicyValueModel, PolicyValueModels }
import org.deeplearning4j.scalphagozero.simulation.ZeroSimulator
import org.deeplearning4j.scalphagozero.util.ObjectSizer

import scala.util.Random

/**
  * Main demo of the project. Creates two opponents, a black and a white
  * AlphaGoZero agent, that play some number of games against each other. The experience
  * gained from these games is used to train the black agent.
  *
  * @author Max Pumperla
  * @author Barry Becker
  */
class Demo() {

  val MODELS_PATH = "models/"
  val input = Input()

  def run(): Unit = {

    val size = input.getInteger("What size go board?", 9, 3, 25)
    val numLayers = input.getInteger("How many residual blocks to use?", 5, 1, 40)
    val encoder = ZeroEncoder(size)
    val model = getModel(numLayers, encoder)
    println("The initial size of the model is: " + ObjectSizer.getSizeKB(model))
    val roundsPerMove = input.getInteger("How many MCTS rounds per move?", 100, 1, 1000)

    val rnd = new Random(1)
    val blackAgent = ZeroAgent.forSelfPlay(model, encoder, roundsPerMove, rand = rnd)
    val whiteAgent = ZeroAgent.forSelfPlay(model, encoder, roundsPerMove, rand = rnd)

    val episodes = input.getInteger("How many episodes should we run for?", 5, 0, 3000)
    val batchSize = input.getInteger("What batch size?", 5, 2, 100)
    val trainer = Trainer(batchSize)
    val _ = trainer.runSimulationsAndTrain(
      episodes,
      makeAgents = { _ => (blackAgent, whiteAgent) },
      parallelGames = 1
    )

    println(">>> Training phase done! You can use black to play as an AI agent now.\n")
    if (episodes > 0)
      optionallySaveModel(blackAgent.model, size, numLayers)

    // Human match: eval settings (no Dirichlet / temperature) + board-scaled komi default.
    val playAgent = ZeroAgent.forEval(blackAgent.model, encoder, roundsPerMove, rand = rnd)
    val humanAgent = new HumanAgent()
    val defaultKomiUnits = if (size <= 9) 0 else 6 // prompt is "0.5 + N" → 0.5 on small boards
    val komi = input.getInteger("How much komi for white? 0.5 +", defaultKomiUnits, 0, 7)
    val _ = ZeroSimulator.simulateGame(playAgent, humanAgent, playAgent.encoder.boardSize, komi + 0.5f)
  }

  private def getModel(numLayers: Int, encoder: ZeroEncoder): PolicyValueModel = {
    val backend = MlBackend.fromEnvOrDefault
    val c: Character =
      input.charQuery("Do you want to load pre-trained model?", Seq('y', 'n'), Some('y'))
    if (c.toString.toUpperCase() == "Y") {
      val defaultExt = if (backend == MlBackend.Storch) "storch" else "model"
      val fname = input.textQuery(
        "Load from which file?",
        s"${MODELS_PATH}model_size_${encoder.boardSize}_layers_$numLayers.$defaultExt"
      )
      PolicyValueModels.load(backend, Path.of(fname))
    } else PolicyValueModels.create(backend, numLayers, encoder.numPlanes, encoder.boardSize)
  }

  private def optionallySaveModel(model: PolicyValueModel, size: Int, numLayers: Int): Unit = {
    val c: Character =
      input.charQuery("Do you want to first save the result of this model?", Seq('y', 'n'), Some('y'))
    if (c.toString.toUpperCase() == "Y") {
      val backend = MlBackend.fromEnvOrDefault
      val defaultExt = if (backend == MlBackend.Storch) "storch" else "model"
      val fname =
        input.textQuery("Save to which file?", s"${MODELS_PATH}model_size_${size}_layers_$numLayers.$defaultExt")
      model.save(Path.of(fname))
    }
  }
}
