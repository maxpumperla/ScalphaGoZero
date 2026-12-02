package org.deeplearning4j.scalphagozero.ml.storch

import org.bytedeco.javacpp.Pointer
import torch.nn.modules.Module

/**
  * JavaCPP/LibTorch helpers. Storch modules wrap bytedeco Pointers; without retaining
  * them, G1 can collect wrappers while native graphs still reference the memory
  * (SIGSEGV in libjnitorch during register_module / forward).
  */
private[storch] object NativeModuleSupport {

  /** Keep the underlying native Module Pointer alive for the life of the JVM process. */
  def retain(module: Module): Unit = {
    val native = module.getClass.getMethod("nativeModule").invoke(module)
    native match {
      case p: Pointer =>
        val _ = p.retainReference()
      case _ =>
        ()
    }
  }

  def retainAll(modules: Module*): Unit =
    modules.foreach(retain)
}
