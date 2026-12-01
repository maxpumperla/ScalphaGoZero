package org.deeplearning4j.scalphagozero.gtp

import java.nio.file.Path

import org.deeplearning4j.scalphagozero.agents.ZeroAgent
import org.deeplearning4j.scalphagozero.board.{ BlackPlayer, GameState, WhitePlayer }
import org.deeplearning4j.scalphagozero.scoring.GameResult.DEFAULT_KOMI
import ScalphaGoEngine._
import org.deeplearning4j.scalphagozero.encoders.ZeroEncoder
import org.deeplearning4j.scalphagozero.ml.{ MlBackend, PolicyValueModel, PolicyValueModels }
import org.lisoft.gonector.{ GoEngine, Player }

import scala.compiletime.uninitialized
import scala.util.Random

object ScalphaGoEngine {
  val DEBUG = false
  val NAME = "ScalphaGoZero"
  val VERSION = "1.2.0"
  /** Match Sabaki's common small-board default; GTP `boardsize` still overrides. */
  val DEFAULT_SIZE = 9

  val ROUNDS_PER_MOVE = 100
  /** Default residual-block count when GTP does not pass `--layers` (5×5 checkpoints use 2). */
  val DEFAULT_NUM_LAYERS = 2
}

/**
  * Implement Go Text Protocol (GTP) for ScalphaGoZero robot.
  * The NN model is loaded from /models as `model_size_<boardSize>_layers_<numLayers>.storch`
  * (Storch binary). Use [[MlBackend]] / `SCALPHAGO_ML_BACKEND` if a non-default backend is needed.
  *
  * @author Barry Becker
  */
case class ScalphaGoEngine(
    numLayers: Int = DEFAULT_NUM_LAYERS,
    rnd: Random = new Random(),
    roundsPerMove: Int = ROUNDS_PER_MOVE,
    backend: MlBackend = MlBackend.Storch
) extends GoEngine {

  private var boardSize = DEFAULT_SIZE
  private var komi = DEFAULT_KOMI

  private var game: GameState = uninitialized

  private var encoder: ZeroEncoder = uninitialized
  private var model: PolicyValueModel = uninitialized

  private var blackZeroAgent: ZeroAgent = uninitialized
  private var whiteZeroAgent: ZeroAgent = uninitialized
  private var modelLoadedForSize: Int = -1

  // Defer Dual-ResNet load until boardsize/genmove — avoids loading a default 5×5 net
  // only to throw it away when Sabaki sends a different boardsize.
  game = GameState.newGame(boardSize)

  def getName: String = NAME

  def getVersion: String = VERSION

  override def canScore = false

  def setKomi(theKomi: Float): Unit = {
    komi = theKomi
    System.err.println("komi = " + komi)
  }

  def resizeBoard(size: Int): Boolean =
    if (size < 3 || size > 19) {
      false
    } else {
      boardSize = size
      encoder = ZeroEncoder(boardSize)
      // Reload weights only when board size changes — avoids native OOM from repeated .storch loads.
      if (modelLoadedForSize != boardSize) {
        model = getModel(numLayers)
        modelLoadedForSize = boardSize
      }

      blackZeroAgent = ZeroAgent.forEval(model, encoder, roundsPerMove, rand = rnd)
      whiteZeroAgent = ZeroAgent.forEval(model, encoder, roundsPerMove, rand = rnd)

      newGame()
      true
    }

  /** Load checkpoint + agents on first play command if GTP skipped boardsize. */
  private def ensureModelLoaded(): Unit =
    if (modelLoadedForSize != boardSize) {
      val ok = resizeBoard(boardSize)
      require(ok, s"Failed to initialize board size $boardSize")
    }

  def newGame(): Unit =
    game = GameState.newGame(boardSize)

  def addMove(move: org.lisoft.gonector.Move, player: Player): Boolean = {
    import org.deeplearning4j.scalphagozero.board
    ensureModelLoaded()

    if (game.nextPlayer == BlackPlayer && player == Player.WHITE ||
        game.nextPlayer == WhitePlayer && player == Player.BLACK) {
      false
    } else {
      try {
        val nextMove = toBoardMove(move)
        if (!game.isValidMove(nextMove)) false
        else {
          game = game.applyMove(nextMove)
          true
        }
      } catch {
        case e: Exception =>
          System.err.println(
            s"[ScalphaGoEngine] addMove rejected ($move, $player) on ${boardSize}x$boardSize: ${e.getMessage}"
          )
          false
      }
    }
  }

  /**
    * GTP genmove. Never disguises a rejected play as a clean resignation (#41):
    * on apply failure, log and fall back to Pass for the side to play; RESIGN only if Pass also fails.
    * Soft-fails on agent exceptions so Sabaki gets a Pass instead of a dead engine (native SIGSEGV
    * still kills the JVM — use Temurin 21 via [[gtpClient.sh]]).
    */
  def nextMove(player: Player): org.lisoft.gonector.Move = {
    ensureModelLoaded()
    assert(game != null, "Game object is not yet initialized.")
    if (game.isOver) {
      System.err.println(
        s"[ScalphaGoEngine] genmove requested after game over (lastMove=${game.lastMove}); returning RESIGN"
      )
      return org.lisoft.gonector.Move.RESIGN
    }
    import org.deeplearning4j.scalphagozero.board
    val selectedMove =
      try {
        if (player == Player.BLACK) blackZeroAgent.selectMove(game)
        else if (player == Player.WHITE) whiteZeroAgent.selectMove(game)
        else throw new IllegalArgumentException("unexpected player: " + player)
      } catch {
        case e: Throwable =>
          System.err.println(
            s"[ScalphaGoEngine] selectMove failed for $player: ${e.getClass.getSimpleName}: ${e.getMessage}"
          )
          e.printStackTrace(System.err)
          board.Move.Pass
      }
    val chosen = selectedMove match {
      case board.Move.Pass    => org.lisoft.gonector.Move.PASS
      case board.Move.Resign  => org.lisoft.gonector.Move.RESIGN
      case board.Move.Play(p) => new org.lisoft.gonector.Move(p.col - 1, p.row - 1)
    }
    if (addMove(chosen, player)) chosen
    else {
      val side = sideToPlayGonector
      System.err.println(
        s"[ScalphaGoEngine] rejected genmove play=$chosen for $player " +
          s"(sideToPlay=$side, lastMove=${game.lastMove}); falling back to Pass"
      )
      if (addMove(org.lisoft.gonector.Move.PASS, side)) org.lisoft.gonector.Move.PASS
      else {
        System.err.println(
          s"[ScalphaGoEngine] Pass also rejected for $side; returning RESIGN as last resort"
        )
        org.lisoft.gonector.Move.RESIGN
      }
    }
  }

  private def sideToPlayGonector: Player =
    if (game.nextPlayer == BlackPlayer) Player.BLACK else Player.WHITE

  private def toBoardMove(move: org.lisoft.gonector.Move): org.deeplearning4j.scalphagozero.board.Move = {
    import org.deeplearning4j.scalphagozero.board
    move.x match {
      case -2 => board.Move.Pass
      case -1 => board.Move.Resign
      case _  => board.Move.Play(move.y + 1, move.x + 1)
    }
  }

  def getGameState: GameState = game

  private def getModel(numLayers: Int): PolicyValueModel = {
    val ext = if (backend == MlBackend.Storch) "storch" else "model"
    // Prefer overnight-trained weights when present, then the shipped checkpoint.
    // 9×9 ships as layers_3; 5×5 as layers_2.
    val layerOrder = (numLayers +: Seq(3, 2, 5, 4).filter(_ != numLayers)).distinct
    val candidates = layerOrder.flatMap { n =>
      Seq(
        Path.of(s"models/model_size_${boardSize}_layers_${n}_trained.$ext"),
        Path.of(s"models/model_size_${boardSize}_layers_$n.$ext")
      )
    }
    val path = candidates.find(p => p.toFile.exists()).getOrElse {
      throw new IllegalArgumentException(
        s"No checkpoint found for board $boardSize. Tried: " +
          candidates.map(_.toString).mkString(", ")
      )
    }
    System.err.println(s"[ScalphaGoEngine] loading $path")
    PolicyValueModels.load(backend, path)
  }
}
