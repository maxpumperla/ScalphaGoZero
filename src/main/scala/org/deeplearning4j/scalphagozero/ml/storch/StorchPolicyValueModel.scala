package org.deeplearning4j.scalphagozero.ml.storch

import java.io.{DataInputStream, DataOutputStream, FileInputStream, FileOutputStream}
import java.nio.file.Path

import org.bytedeco.javacpp.PointerScope
import org.deeplearning4j.scalphagozero.ml.{ ComputeDevice, PolicyValueModel, Prediction, TrainingBatch }
import torch.{Default, Device, DeviceType, Float32, Tensor}
import torch.nn.functional as F
import torch.nn.modules.Module
import torch.nn.modules.batchnorm.BatchNorm2d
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
    private val learningRate: Double,
    val computeDevice: ComputeDevice
) extends PolicyValueModel {

  private val torchDevice: Device = computeDevice match {
    case ComputeDevice.Cpu  => Device.CPU
    case ComputeDevice.Cuda => StorchPolicyValueModel.CudaDevice
  }

  // Built on the first fit. Constructing it during load walks every CUDA parameter through
  // JavaCPP and has been corrupting the heap before eval reaches its first game.
  private lazy val optimizer = Adam(net.parameters(true), lr = learningRate)

  override def deviceName: String = computeDevice match {
    case ComputeDevice.Cpu  => "cpu"
    case ComputeDevice.Cuda => "cuda"
  }

  override def predict(state: Array[Float], shape: Array[Int]): Prediction =
    predictBatch(state, shape).head

  override def predictBatch(states: Array[Float], shape: Array[Int]): Array[Prediction] =
    StorchPolicyValueModel.NativeLock.synchronized {
      val scope = new PointerScope()
      try {
        val n = shape(0)
        require(n > 0, "predictBatch needs at least one row")
        require(shape.length == 4, s"expected NCHW rank 4, got ${shape.toSeq}")
        require(
          shape(1) == net.planes && shape(2) == net.boardSize && shape(3) == net.boardSize,
          s"shape ${shape.toSeq} incompatible with planes=${net.planes} boardSize=${net.boardSize}"
        )
        require(
          states.length == shape.product,
          s"states length ${states.length} != shape product ${shape.product}"
        )
        net.eval()
        val x = toTensor(states, shape)
        val (policyLogits, valueLogits) = net.forward(x)
        val numMoves = policyLogits.shape.apply(1).asInstanceOf[Number].intValue()
        // Materialize JVM values before scope.close() frees native tensors.
        val probs = doubles(F.softmax(policyLogits, dim = 1))
        val values = doubles(torch.tanh(valueLogits))
        Array.tabulate(n) { i =>
          Prediction(probs.slice(i * numMoves, (i + 1) * numMoves), values(i))
        }
      } finally scope.close()
    }

  def fitLoss(batch: TrainingBatch): Double =
    StorchPolicyValueModel.NativeLock.synchronized {
      // Create Adam before any PointerScope. The first touch inside a scope
      // retains the optimizer, and close() then frees it, so later steps in
      // the same generation run on a deallocated Adam.
      val opt = optimizer
      val scope = new PointerScope()
      try {
        val n = batch.stateShape(0)
        val expectedMoves = net.boardSize * net.boardSize + 1
        require(
          batch.policyTarget.length == n * expectedMoves,
          s"policyTarget length ${batch.policyTarget.length} != $n * $expectedMoves"
        )
        require(batch.valueTarget.length == n, s"valueTarget length ${batch.valueTarget.length} != $n")
        net.train(true)
        val x = toTensor(batch.states, batch.stateShape)
        val policyTarget = toTensor(batch.policyTarget, Array(n, expectedMoves))
        val valueTarget = toTensor(batch.valueTarget, Array(n, 1))
        opt.zeroGrad()
        val (policyLogits, valueLogits) = net.forward(x)
        val logProbs = F.log_softmax(policyLogits, dim = 1)
        val policyLoss = -(policyTarget * logProbs).sum() / n.toDouble
        val valuePred = torch.tanh(valueLogits)
        val valueLoss = F.mse_loss(valuePred, valueTarget)
        val loss = policyLoss + valueLoss
        loss.backward()
        opt.step()
        doubles(loss.cpu().flatten()).head
      } finally scope.close()
    }

  override def fit(batch: TrainingBatch): Unit = {
    val _ = fitLoss(batch)
  }

  override def save(path: Path): Unit = StorchPolicyValueModel.NativeLock.synchronized {
    val dict = StorchPolicyValueModel.snapshotState(net)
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
    val params = StorchPolicyValueModel.snapshotState(net).values.flatMap { t =>
      doubles(t.cpu().flatten())
    }
    params.take(limit).toArray
  }

  private def toTensor(data: Array[Float], shape: Array[Int]): Tensor[Float32] = {
    val t = torch.floatTensor(data.toIndexedSeq).reshape(shape.toIndexedSeq*)
    computeDevice match {
      case ComputeDevice.Cpu => t
      case ComputeDevice.Cuda => t.to(torchDevice).asInstanceOf[Tensor[Float32]]
    }
  }

  private def doubles(t: Tensor[?]): Array[Double] =
    t.toArray.map {
      case n: Number => n.doubleValue()
      case other     => other.toString.toDouble
    }
}

object StorchPolicyValueModel {

  /**
    * Index 0, not [[Device.CUDA]]. That constant uses index -1 ("current device").
    * `Module.to` on this JavaCPP build reads that -1 as a pointer and access-violates
    * at 0xffffffffffffffff when the CUDA context is not already current.
    * Lazy: constructing it initializes CUDA, which eval must not do.
    */
  private[storch] lazy val CudaDevice: Device = Device(DeviceType.CUDA, 0.toByte)

  private val DefaultLr = 0.01

  /** LibTorch / JavaCPP is not safe for concurrent Module construction in one JVM. */
  private[storch] val NativeLock = new Object

  /**
    * Direct parameters and buffers only. Recursive `named_parameters` calls
    * `shared_from_this` on this root, and JavaCPP did not allocate it with `shared_ptr`.
    */
  private def directTensors(module: Module): Seq[(String, Tensor[?])] = {
    val params = module.named_parameters(recurse = false).toSeq
    val buffers = module.named_buffers(recurse = false).toSeq
    // BatchNorm keeps running stats on the C++ impl, not in named_buffers(false).
    val tracked = module match {
      case bn: BatchNorm2d[?] =>
        Seq(
          "running_mean" -> bn.running_mean(),
          "running_var" -> bn.running_var(),
          "num_batches_tracked" -> bn.num_batches_tracked()
        )
      case _ => Nil
    }
    params ++ buffers ++ tracked
  }

  private[storch] def snapshotState(root: Module): Map[String, Tensor[?]] = {
    val acc = scala.collection.mutable.LinkedHashMap.empty[String, Tensor[?]]
    def walk(module: Module, prefix: String): Unit = {
      directTensors(module).foreach { case (name, tensor) =>
        val key = if (prefix.isEmpty) name else s"$prefix.$name"
        acc(key) = tensor
      }
      module.namedChildren.foreach { case (child, sub) =>
        val next = if (prefix.isEmpty) child else s"$prefix.$child"
        walk(sub, next)
      }
    }
    walk(root, "")
    acc.toMap
  }

  private[storch] def copyStateDict(root: Module, state: Map[String, Tensor[?]]): Unit = {
    val copied = scala.collection.mutable.Set.empty[String]
    def walk(module: Module, prefix: String): Unit = {
      directTensors(module).foreach { case (name, param) =>
        val key = if (prefix.isEmpty) name else s"$prefix.$name"
        state.get(key).foreach { value =>
          torch.noGrad { val _ = param.copy_(value) }
          val _ = copied.add(key)
        }
      }
      module.namedChildren.foreach { case (child, sub) =>
        val next = if (prefix.isEmpty) child else s"$prefix.$child"
        walk(sub, next)
      }
    }
    walk(root, "")
    val missing = state.keySet -- copied
    require(
      missing.isEmpty,
      s"checkpoint keys not found on the module: ${missing.toSeq.sorted.take(12).mkString(", ")}"
    )
  }

  def create(
      blocks: Int,
      planes: Int,
      boardSize: Int,
      device: Option[ComputeDevice] = None
  ): PolicyValueModel = NativeLock.synchronized {
    prepareNative(device)
    given Default[Float32] = Default.float32
    // Resolve the device before the first module walk so CUDA is initialized.
    val resolved = resolveDevice(device)
    val net = new DualResNetNet(planes, boardSize, blocks)
    place(net, resolved)
    new StorchPolicyValueModel(net, DefaultLr, resolved)
  }

  def load(
      path: Path,
      device: Option[ComputeDevice] = None,
      learningRate: Double = DefaultLr
  ): PolicyValueModel = NativeLock.synchronized {
    prepareNative(device)
    given Default[Float32] = Default.float32
    val resolved = resolveDevice(device)
    val net = readNet(path)
    place(net, resolved)
    new StorchPolicyValueModel(net, learningRate, resolved)
  }

  /**
    * Load two checkpoints on CPU, then move both. A recursive `named_parameters` calls
    * `shared_from_this` on the root module, which JavaCPP did not allocate with
    * `shared_ptr`, and that read access-violates at 0xffffffffffffffff.
    */
  def loadPair(
      first: Path,
      second: Path,
      device: Option[ComputeDevice] = None
  ): (PolicyValueModel, PolicyValueModel) = NativeLock.synchronized {
    prepareNative(device)
    given Default[Float32] = Default.float32
    val resolved = resolveDevice(device)
    val net1 = readNet(first)
    val net2 = readNet(second)
    place(net1, resolved)
    place(net2, resolved)
    (
      new StorchPolicyValueModel(net1, DefaultLr, resolved),
      new StorchPolicyValueModel(net2, DefaultLr, resolved)
    )
  }

  private def readNet(path: Path)(using Default[Float32]): DualResNetNet = {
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
      StorchPolicyValueModel.copyStateDict(net, loaded.toMap)
      net
    } finally in.close()
  }

  def tryCreate(blocks: Int, planes: Int, boardSize: Int): Option[PolicyValueModel] =
    try Some(create(blocks, planes, boardSize))
    catch {
      case e: Throwable =>
        System.err.println(s"Storch create failed: ${e.getClass.getSimpleName}: ${e.getMessage}")
        None
    }

  /** GPU builds must map torch_cuda before the first torch class init, except CPU eval. */
  private def prepareNative(device: Option[ComputeDevice]): Unit =
    if (!device.contains(ComputeDevice.Cpu)) CudaBootstrap.preload()

  private def resolveDevice(requested: Option[ComputeDevice]): ComputeDevice = {
    // Do not touch torch.cuda when the caller asked for CPU. isAvailable initializes
    // CUDA, and the following state-dict load then crashes inside named_parameters.
    val resolved = requested match {
      case Some(ComputeDevice.Cpu) => ComputeDevice.Cpu
      case other =>
        val cudaOk =
          try torch.cuda.isAvailable
          catch { case _: Throwable => false }
        other match {
          case Some(ComputeDevice.Cuda) => ComputeDevice.resolve("cuda", cudaOk)
          case _                         => ComputeDevice.fromEnvOrDefault(cudaOk)
        }
    }
    val name = resolved match {
      case ComputeDevice.Cpu  => "cpu"
      case ComputeDevice.Cuda => "cuda"
    }
    println(s"device=$name")
    resolved
  }

  private def place(net: DualResNetNet, device: ComputeDevice): Unit =
    device match {
      // Already on CPU. Module.to(CPU) access-violates in torch_cpu.dll on a later load.
      case ComputeDevice.Cpu => ()
      case ComputeDevice.Cuda =>
        val _ = net.to(CudaDevice)
    }
}
