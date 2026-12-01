package org.deeplearning4j.scalphagozero.benchmark

import java.io.{ File, FileWriter, PrintWriter }
import java.time.LocalDate
import java.time.format.DateTimeFormatter

final case class StrengthProxyResult(
    games: Int,
    challengerWins: Int,
    opponentWins: Int
) {
  def winRate: Double = if (games == 0) 0.0 else challengerWins.toDouble / games
}

final case class BenchmarkResult(
    date: String,
    configName: String,
    scalphaGoVersion: String,
    gitSha: String,
    scalaVersion: String,
    nd4jVersion: String,
    os: String,
    cpu: String,
    gpu: String,
    numCores: Int,
    maxHeapMb: Long,
    boardSize: Int,
    residualBlocks: Int,
    batchSize: Int,
    roundsPerMove: Int,
    episodes: Int,
    simulationSeconds: Double,
    trainingSeconds: Double,
    secondsPerEpisode: Double,
    secondsTrainingPerBatch: Double,
    totalSeconds: Double,
    peakHeapMb: Long,
    strengthGames: Int,
    challengerWins: Int,
    opponentWins: Int,
    strengthWinRate: Double,
    notes: String,
    evalBatchSize: Int = 1,
    parallelGames: Int = 1,
    device: String = "cpu"
)

object BenchmarkResult {

  val CsvPath = "performance/benchmark-results.csv"

  val Header: String =
    "date,configName,ScalphaGoVersion,gitSha,scalaVersion,nd4jVersion,OS,CPU,GPU,numCores,maxHeapMB," +
      "boardSize,numResidualBlocks,batchSize,mcPlayoutsPerMove,numEpisodes," +
      "simulationSeconds,trainingSeconds,secondsPerEpisode,secondsTrainingPerBatch,totalSeconds,peakHeapMB," +
      "strengthGames,challengerWins,opponentWins,strengthWinRate,notes," +
      "evalBatchSize,parallelGames,device"

  def appendCsv(result: BenchmarkResult, path: String = CsvPath): Unit = {
    val file = new File(path)
    val parent = file.getParentFile
    if (parent != null && !parent.exists()) {
      val _ = parent.mkdirs()
    }

    val writeHeader = !file.exists() || file.length() == 0
    val pw = new PrintWriter(new FileWriter(file, true))
    try {
      if (writeHeader) pw.println(Header)
      pw.println(toCsvRow(result))
    } finally pw.close()
  }

  def today: String = LocalDate.now().format(DateTimeFormatter.ISO_LOCAL_DATE)

  private def toCsvRow(r: BenchmarkResult): String =
    Seq(
      r.date,
      quote(r.configName),
      quote(r.scalphaGoVersion),
      quote(r.gitSha),
      quote(r.scalaVersion),
      quote(r.nd4jVersion),
      quote(r.os),
      quote(r.cpu),
      quote(r.gpu),
      r.numCores.toString,
      r.maxHeapMb.toString,
      r.boardSize.toString,
      r.residualBlocks.toString,
      r.batchSize.toString,
      r.roundsPerMove.toString,
      r.episodes.toString,
      f"${r.simulationSeconds}%.2f",
      f"${r.trainingSeconds}%.2f",
      f"${r.secondsPerEpisode}%.2f",
      f"${r.secondsTrainingPerBatch}%.2f",
      f"${r.totalSeconds}%.2f",
      r.peakHeapMb.toString,
      r.strengthGames.toString,
      r.challengerWins.toString,
      r.opponentWins.toString,
      f"${r.strengthWinRate}%.4f",
      quote(r.notes),
      r.evalBatchSize.toString,
      r.parallelGames.toString,
      quote(r.device)
    ).mkString(",")

  private def quote(s: String): String = "\"" + s.replace("\"", "\"\"") + "\""
}
