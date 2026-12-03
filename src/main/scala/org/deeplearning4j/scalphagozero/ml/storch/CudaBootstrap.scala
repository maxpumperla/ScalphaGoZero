package org.deeplearning4j.scalphagozero.ml.storch

import java.util.concurrent.atomic.AtomicBoolean

import org.bytedeco.javacpp.Loader

/**
  * Map the CUDA runtime and `torch_cuda` before any `torch.*` class initializes.
  *
  * On Windows the GPU LibTorch jar also contains `torch_cpu`. The first touch of
  * `org.bytedeco.pytorch.global.torch` loads that CPU entry point, caches
  * `cuda_is_available` as false, and later `LoadLibrary` of `c10_cuda.dll` does
  * not change the answer. Preloading the CUDA DLLs, then `torch_cuda`, makes
  * the same process report the device. A JVM without
  * `org.bytedeco.javacpp.platform.extension=-gpu` skips this and stays on CPU.
  */
object CudaBootstrap {

  private val loaded = new AtomicBoolean(false)

  private val classes: Array[String] = Array(
    "org.bytedeco.cuda.global.cudart",
    "org.bytedeco.cuda.global.cublas",
    "org.bytedeco.cuda.global.cudnn",
    "org.bytedeco.pytorch.global.torch_cuda"
  )

  def preload(): Unit = {
    if (!loaded.compareAndSet(false, true)) return
    val extension = System.getProperty("org.bytedeco.javacpp.platform.extension", "")
    if (!extension.contains("gpu")) return
    classes.foreach { name =>
      try {
        val _ = Loader.load(Class.forName(name))
      } catch {
        case t: Throwable =>
          System.err.println(
            s"CUDA preload failed for $name: ${t.getClass.getSimpleName}: ${t.getMessage}"
          )
      }
    }
    // Make device 0 current before any Module.to. A cold context plus device index -1
    // crashes inside LibTorch's Module.to on this Windows build.
    try {
      val rc = org.bytedeco.cuda.global.cudart.cudaSetDevice(0)
      if (rc != 0)
        System.err.println(s"cudaSetDevice(0) returned $rc")
    } catch {
      case t: Throwable =>
        System.err.println(s"cudaSetDevice(0) failed: ${t.getClass.getSimpleName}: ${t.getMessage}")
    }
  }
}
