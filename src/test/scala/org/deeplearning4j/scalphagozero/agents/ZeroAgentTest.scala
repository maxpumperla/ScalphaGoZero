package org.deeplearning4j.scalphagozero.agents

import org.deeplearning4j.scalphagozero.board.{ BlackPlayer, GameState, GoBoard, Move }
import org.deeplearning4j.scalphagozero.board.Move.Play
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.scalatest.funspec.AnyFunSpec
import org.deeplearning4j.scalphagozero.integration.IntegrationFixtures

import scala.util.Random

/**
  * @author Barry Becker
  */
class ZeroAgentTest extends AnyFunSpec {

  describe("A ZeroAgent selecting a move") {

    val model = IntegrationFixtures.loadTestModel()
    val encoder = new ZeroEncoder(5)
    val zeroAgent = new ZeroAgent(model, encoder, roundsPerMove = 20, c = 2.0, rand = new Random(1))

    val gameState = createSimple5x5GameState()
    val move = zeroAgent.selectMove(gameState)

    it("should have selected move") {
      // Deterministic under frozen Storch test checkpoint + visit argmax; Pass omitted while Plays remain
      assert(move == Play(4, 3))
    }
  }

  // 1 .O.O.
  // 2 OOOO.
  // 3 .XX.X
  // 4 .X.X.
  // 5 .XOX.
  //   12345
  private def createSimple5x5GameState(): GameState = {
    var state = GameState(GoBoard(5), BlackPlayer)
    state = state.applyMove(Play(3, 3))
    state = state.applyMove(Play(2, 3)) // white
    state = state.applyMove(Play(3, 2))
    state = state.applyMove(Play(2, 2)) // white
    state = state.applyMove(Play(4, 2))
    state = state.applyMove(Play(2, 1)) // white
    state = state.applyMove(Play(4, 4))
    state = state.applyMove(Play(5, 3)) // white
    state = state.applyMove(Play(5, 2))
    state = state.applyMove(Play(2, 4)) // white
    state = state.applyMove(Play(3, 5))
    state = state.applyMove(Play(1, 4)) // white
    state = state.applyMove(Play(5, 4))
    state = state.applyMove(Play(1, 2)) // white
    //println(state.board)
    state
  }
}
