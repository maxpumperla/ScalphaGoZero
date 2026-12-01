package org.deeplearning4j.scalphagozero.ml

/** Where the Storch Dual ResNet and its tensors live. */
enum ComputeDevice {
  case Cpu, Cuda
}

object ComputeDevice {

  val EnvVar = "SCALPHAGO_DEVICE"

  /**
    * @param name `auto`, `cpu`, or `cuda` (case-insensitive)
    * @param cudaAvailable result of `torch.cuda.isAvailable` at the call site
    */
  def resolve(name: String, cudaAvailable: Boolean): ComputeDevice =
    name.trim.toLowerCase match {
      case "auto" => if (cudaAvailable) ComputeDevice.Cuda else ComputeDevice.Cpu
      case "cpu"  => ComputeDevice.Cpu
      case "cuda" =>
        if (cudaAvailable) ComputeDevice.Cuda
        else
          throw new IllegalStateException(
            "SCALPHAGO_DEVICE=cuda but CUDA is unavailable. The CPU LibTorch jar is on the classpath, or the driver cannot see a GPU."
          )
      case other =>
        throw new IllegalArgumentException(
          s"Unknown SCALPHAGO_DEVICE '$other'. Use auto, cpu, or cuda."
        )
    }

  /** Reads [[EnvVar]], defaulting to `auto`. Prints one line when auto falls back to CPU. */
  def fromEnvOrDefault(cudaAvailable: Boolean): ComputeDevice = {
    val name = sys.env.getOrElse(EnvVar, "auto")
    val device = resolve(name, cudaAvailable)
    if (name.trim.equalsIgnoreCase("auto") && !cudaAvailable)
      println("SCALPHAGO_DEVICE=auto: CUDA unavailable, using CPU")
    device
  }
}
