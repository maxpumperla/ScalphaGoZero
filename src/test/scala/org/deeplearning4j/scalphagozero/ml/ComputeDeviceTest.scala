package org.deeplearning4j.scalphagozero.ml

import org.scalatest.funspec.AnyFunSpec

class ComputeDeviceTest extends AnyFunSpec {

  describe("ComputeDevice.resolve") {
    it("uses CUDA for auto when CUDA is available") {
      assert(ComputeDevice.resolve("auto", cudaAvailable = true) == ComputeDevice.Cuda)
    }

    it("uses CPU for auto when CUDA is unavailable") {
      assert(ComputeDevice.resolve("auto", cudaAvailable = false) == ComputeDevice.Cpu)
    }

    it("accepts cpu and cuda regardless of case") {
      assert(ComputeDevice.resolve("CPU", cudaAvailable = true) == ComputeDevice.Cpu)
      assert(ComputeDevice.resolve("cuda", cudaAvailable = true) == ComputeDevice.Cuda)
    }

    it("rejects cuda when CUDA is unavailable") {
      val ex = intercept[IllegalStateException] {
        ComputeDevice.resolve("cuda", cudaAvailable = false)
      }
      assert(ex.getMessage.contains("CPU"))
      assert(ex.getMessage.toLowerCase.contains("driver"))
    }

    it("rejects unknown names") {
      val ex = intercept[IllegalArgumentException] {
        ComputeDevice.resolve("mps", cudaAvailable = true)
      }
      assert(ex.getMessage.contains("auto"))
      assert(ex.getMessage.contains("cpu"))
      assert(ex.getMessage.contains("cuda"))
    }
  }
}
