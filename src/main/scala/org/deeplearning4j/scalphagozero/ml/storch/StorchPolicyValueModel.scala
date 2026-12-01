package org.deeplearning4j.scalphagozero.ml.storch

import java.io.{DataInputStream, DataOutputStream, FileInputStream, FileOutputStream}
import java.nio.file.Path

import org.bytedeco.javacpp.PointerScope
import org.deeplearning4j.scalphagozero.ml.{ PolicyValueModel, Prediction, TrainingBatch }
import torch.{Default, Float32, Tensor}
import torch.nn.functional as F
import torch.optim.Adam

/**
  * Storch Dual-ResNet policy/value model. Checkpoint format: custom binary `.storch`
  * (state_dict floats + shapes). Not compatible with DL4J `.model` ZIP files.
  *
  * With `nopointergc=true`, temporary LibTorch tensors are not freed by the JVM GC.
  * Each [[predict]] / [[fit]] therefore runs inside a [[PointerScope]] so intermediates
  * are deallocated after results are copied out (model params are created outside these scopes).
  */
final class StorchPolicyValueModel private (
    private val net: DualResNetNet,
    private val learningRate: Double
) extends PolicyValueModel {

  private val optimizer = Adam(net.parameters(true), lr = learningRate)

  override def predict(state: Array[Float], shape: Array[Int]): Prediction =
    StorchPolicyValueModel.NativeLock.synchronized {
      val scope = new PointerScope()
      try {
        net.eval()
        val x = toTensor(state, shape)
        val (policyLogits, valueLogits) = net.forward(x)
        // Materialize JVM values before scope.close() frees native tensors.
        val policy = F.softmax(policyLogits, dim = 1).toArray.map(_.asInstanceOf[Number].doubleValue())
        val value = torch.tanh(valueLogits).item().asInstanceOf[Number].doubleValue()
        Prediction(policy, value)
      } finally scope.close()
    }

  override def fit(batch: TrainingBatch): Unit =
    StorchPolicyValueModel.NativeLock.synchronized {
      val scope = new PointerScope()
      try {
        net.train(true)
        val n = batch.stateShape(0)
        val numMoves = batch.policyTarget.length / n
        val x = toTensor(batch.states, batch.stateShape)
        val policyTarget = toTensor(batch.policyTarget, Array(n, numMoves))
        val valueTarget = toTensor(batch.valueTarget, Array(n, 1))

        optimizer.zeroGrad()
        val (policyLogits, valueLogits) = net.forward(x)
        val logProbs = F.log_softmax(policyLogits, dim = 1)
        // Soft cross-entropy: -sum(π * log p) / N
        val policyLoss = -(policyTarget * logProbs).sum() / n.toDouble
        val valuePred = torch.tanh(valueLogits)
        val valueLoss = F.mse_loss(valuePred, valueTarget)
        val loss = policyLoss + valueLoss
        loss.backward()
        optimizer.step()
        ()
      } finally scope.close()
    }

  override def save(path: Path): Unit = StorchPolicyValueModel.NativeLock.synchronized {
    val dict = net.state_dict()
    val out = new DataOutputStream(new FileOutputStream(path.toFile))
    try {
      out.writeUTF("scalphago-storch-v1")
      out.writeInt(net.planes)
      out.writeInt(net.boardSize)
      out.writeInt(net.blocks)
      out.writeInt(dict.size)
      dict.foreach { case (name, tensor) =>
        out.writeUTF(name)
        val shape = tensor.shape.map(_.asInstanceOf[Number].longValue())
        out.writeInt(shape.length)
        shape.foreach(out.writeLong)
        val data = tensor.cpu().flatten().toArray
        out.writeInt(data.length)
        data.foreach {
          case n: Number => out.writeFloat(n.floatValue())
          case other     => out.writeFloat(other.toString.toFloat)
        }
      }
    } finally out.close()
  }

  /** Expose parameter snapshot for tests. */
  def paramFingerprint(limit: Int = 64): Array[Double] = {
    val params = net.parameters(true).flatMap { t =>
      t.cpu().flatten().toArray.map {
        case n: Number => n.doubleValue()
        case o         => o.toString.toDouble
      }
    }
    params.take(limit).toArray
  }

  private def toTensor(data: Array[Float], shape: Array[Int]): Tensor[Float32] = {
    val t = torch.floatTensor(data.toIndexedSeq)
    t.reshape(shape.toIndexedSeq*)
  }
}

object StorchPolicyValueModel {

  private val DefaultLr = 0.01

  /** LibTorch / JavaCPP is not safe for concurrent Module construction in one JVM. */
  private[storch] val NativeLock = new Object

  def create(blocks: Int, planes: Int, boardSize: Int): PolicyValueModel = NativeLock.synchronized {
    given Default[Float32] = Default.float32
    val net = new DualResNetNet(planes, boardSize, blocks)
    new StorchPolicyValueModel(net, DefaultLr)
  }

  def load(path: Path): PolicyValueModel = NativeLock.synchronized {
    given Default[Float32] = Default.float32
    val in = new DataInputStream(new FileInputStream(path.toFile))
    try {
      val magic = in.readUTF()
      require(magic == "scalphago-storch-v1", s"Unknown checkpoint magic: $magic")
      val planes = in.readInt()
      val boardSize = in.readInt()
      val blocks = in.readInt()
      val net = new DualResNetNet(planes, boardSize, blocks)
      val nTensors = in.readInt()
      val loaded = scala.collection.mutable.Map.empty[String, Tensor[?]]
      var i = 0
      while (i < nTensors) {
        val name = in.readUTF()
        val rank = in.readInt()
        val shape = Array.fill(rank)(in.readLong().toInt)
        val len = in.readInt()
        val data = Array.fill(len)(in.readFloat())
        val t: Tensor[?] = torch.floatTensor(data.toIndexedSeq).reshape(shape.toIndexedSeq*)
        loaded(name) = t
        i += 1
      }
      net.load_state_dict(loaded.toMap.asInstanceOf[Map[String, Tensor[torch.DType]]])
      new StorchPolicyValueModel(net, DefaultLr)
    } finally in.close()
  }

  def tryCreate(blocks: Int, planes: Int, boardSize: Int): Option[PolicyValueModel] =
    try Some(create(blocks, planes, boardSize))
    catch {
      case e: Throwable =>
        System.err.println(s"Storch create failed: ${e.getClass.getSimpleName}: ${e.getMessage}")
        None
    }
}
