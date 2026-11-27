package org.deeplearning4j.scalphagozero.app

import java.io.{ BufferedReader, BufferedWriter, InputStreamReader, OutputStreamWriter, Writer }

import org.deeplearning4j.scalphagozero.gtp.ScalphaGoEngine
import org.lisoft.gonector.GoTextProtocol

class GtpClient(engine: ScalphaGoEngine = ScalphaGoEngine()) {

  private val reader: BufferedReader = new BufferedReader(new InputStreamReader(System.in))
  private val writer: Writer = new BufferedWriter(new OutputStreamWriter(System.out))

  // Run the protocol parsing loop
  private val gtp: GoTextProtocol = new GoTextProtocol(reader, writer, engine)

  def run(): Unit = {
    val result = gtp.call()
    // stderr only — stdout is the GTP channel for Sabaki
    System.err.println("GTP result = " + result)
  }
}

object GtpClient {

  /** Optional: `gtp --layers 3` (default auto-picks an existing models/model_size_*_layers_*.storch). */
  def run(args: Array[String]): Unit = {
    var layers = Option.empty[Int]
    var rounds = Option.empty[Int]
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--layers" =>
          require(i + 1 < args.length, "--layers requires a value")
          layers = Some(args(i + 1).toInt); i += 2
        case "--rounds" =>
          require(i + 1 < args.length, "--rounds requires a value")
          rounds = Some(args(i + 1).toInt); i += 2
        case other =>
          throw new IllegalArgumentException(s"Unknown gtp argument: $other")
      }
    }
    val engine = ScalphaGoEngine(
      numLayers = layers.getOrElse(ScalphaGoEngine.DEFAULT_NUM_LAYERS),
      roundsPerMove = rounds.getOrElse(ScalphaGoEngine.ROUNDS_PER_MOVE)
    )
    new GtpClient(engine).run()
  }
}
