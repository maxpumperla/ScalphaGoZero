package org.deeplearning4j.scalphagozero.ml

import java.util.concurrent.{
  CompletableFuture,
  ExecutionException,
  LinkedBlockingQueue,
  TimeUnit,
  TimeoutException
}
import java.util.concurrent.atomic.AtomicBoolean

import scala.collection.mutable.ArrayBuffer

/**
  * One consumer thread owns calls to [[PolicyValueModel.predictBatch]].
  * Game threads enqueue rows and block until those rows complete.
  */
final class InferenceService(
    model: PolicyValueModel,
    evalBatchSize: Int,
    parallelGames: Int,
    coalesceMs: Int = 2,
    requestTimeoutMs: Long = 300000L
) {
  require(evalBatchSize > 0, "evalBatchSize must be positive")

  private val Stop = new Object
  private val closed = new AtomicBoolean(false)

  private final class Pending(val data: Array[Float], val shape: Array[Int], val future: CompletableFuture[Prediction])

  private val pendingQueue = new LinkedBlockingQueue[AnyRef]()

  private val worker = new Thread(() => consume(), "scalphago-inference")
  worker.setDaemon(true)
  worker.start()

  def predict(state: Array[Float], shape: Array[Int]): Prediction =
    predictAll(Array(state), shape).head

  def predictAll(states: Array[Array[Float]], shape: Array[Int]): Array[Prediction] = {
    if (closed.get())
      throw new IllegalStateException("InferenceService is closed")
    require(states.nonEmpty, "predictAll needs at least one row")
    val futures = states.map { row =>
      val future = new CompletableFuture[Prediction]()
      pendingQueue.put(new Pending(row, shape, future))
      future
    }
    val deadline = System.currentTimeMillis() + requestTimeoutMs
    futures.map { future =>
      val waitMs = math.max(1L, deadline - System.currentTimeMillis())
      try future.get(waitMs, TimeUnit.MILLISECONDS)
      catch {
        case _: TimeoutException =>
          val timeout = timeoutFailure()
          val _ = future.completeExceptionally(timeout)
          throw timeout
        case e: ExecutionException =>
          throw Option(e.getCause).getOrElse(e)
      }
    }
  }

  def close(): Unit = {
    if (!closed.compareAndSet(false, true)) return
    pendingQueue.offer(Stop)
    worker.interrupt()
  }

  private def consume(): Unit = {
    var running = true
    while (running) {
      val first =
        try pendingQueue.take()
        catch { case _: InterruptedException => Stop }
      if (first eq Stop) {
        running = false
        failRest(new IllegalStateException("InferenceService is closed"))
      } else {
        val batch = ArrayBuffer[Pending](first.asInstanceOf[Pending])
        fill(batch)
        if (running) running = runBatch(batch)
      }
    }
  }

  /** Pull queued rows up to [[evalBatchSize]], waiting at most [[coalesceMs]] after the first. */
  private def fill(batch: ArrayBuffer[Pending]): Unit = {
    val deadline = System.nanoTime() + coalesceMs.toLong * 1000000L
    while (batch.size < evalBatchSize) {
      val remainingNs = deadline - System.nanoTime()
      val next =
        if (remainingNs <= 0) pendingQueue.poll()
        else
          try pendingQueue.poll(math.max(remainingNs, 1L), TimeUnit.NANOSECONDS)
          catch { case _: InterruptedException => Stop }
      if (next eq Stop) {
        pendingQueue.offer(Stop)
        return
      }
      if (next == null) {
        if (remainingNs <= 0) return
        // poll timed out
        return
      }
      batch += next.asInstanceOf[Pending]
    }
  }

  /** @return false when the worker must stop */
  private def runBatch(batch: ArrayBuffer[Pending]): Boolean = {
    val shape = batch.head.shape.updated(0, batch.size)
    val rowLen = batch.head.data.length
    val flat = new Array[Float](rowLen * batch.size)
    var offset = 0
    batch.foreach { row =>
      System.arraycopy(row.data, 0, flat, offset, rowLen)
      offset += rowLen
    }
    try {
      val preds = model.predictBatch(flat, shape)
      var i = 0
      while (i < batch.size) {
        val _ = batch(i).future.complete(preds(i))
        i += 1
      }
      true
    } catch {
      case e: Throwable =>
        failRows(batch, e)
        failRest(e)
        false
    }
  }

  private def failRows(batch: Iterable[Pending], error: Throwable): Unit =
    batch.foreach { row =>
      val _ = row.future.completeExceptionally(error)
    }

  private def failRest(error: Throwable): Unit = {
    var item = pendingQueue.poll()
    while (item != null) {
      if (item.isInstanceOf[Pending]) {
        val _ = item.asInstanceOf[Pending].future.completeExceptionally(error)
      }
      item = pendingQueue.poll()
    }
  }

  private def timeoutFailure(): TimeoutException =
    new TimeoutException(
      s"inference request timed out after ${requestTimeoutMs}ms (evalBatchSize=$evalBatchSize, parallelGames=$parallelGames)"
    )
}
