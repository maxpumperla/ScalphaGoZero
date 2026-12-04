package org.deeplearning4j.scalphagozero.ml

import java.nio.file.Files

import org.deeplearning4j.scalphagozero.ml.storch.{ CudaBootstrap, StorchPolicyValueModel }
import org.scalatest.funspec.AnyFunSpec
import torch.cuda.isAvailable

class StorchCudaParityTest extends AnyFunSpec {

  private val shape = Array(1, 11, 5, 5)

  private def closeEnough(a: Prediction, b: Prediction): Unit = {
    assert(math.abs(a.value - b.value) < 1e-3)
    val l1 = a.policy.zip(b.policy).map { case (x, y) => math.abs(x - y) }.sum
    assert(l1 < 1e-2)
    ()
  }

  describe("CUDA parity") {
    it("matches a CPU forward and reloads through the current checkpoint reader") {
      CudaBootstrap.preload()
      assume(isAvailable, "CUDA not available")
      val state = Array.fill(11 * 5 * 5)(0.15f)
      val cpu = StorchPolicyValueModel.create(1, 11, 5, Some(ComputeDevice.Cpu))
      val saved = Files.createTempFile("scalphago-cuda-", ".storch")
      saved.toFile.deleteOnExit()
      cpu.save(saved)
      val gpu = StorchPolicyValueModel.load(saved, Some(ComputeDevice.Cuda))
      val cpuPred = cpu.predict(state, shape)
      val gpuPred = gpu.predict(state, shape)
      closeEnough(cpuPred, gpuPred)

      val resaved = Files.createTempFile("scalphago-cuda-back-", ".storch")
      resaved.toFile.deleteOnExit()
      gpu.save(resaved)
      val reloaded = StorchPolicyValueModel.load(resaved, Some(ComputeDevice.Cpu))
      closeEnough(gpuPred, reloaded.predict(state, shape))
    }
  }
}
