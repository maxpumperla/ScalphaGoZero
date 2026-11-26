package org.deeplearning4j.scalphagozero.ml

enum MlBackend {
  case Dl4j, Storch
}

object MlBackend {

  def fromString(s: String): MlBackend =
    s.trim.toLowerCase match {
      case "dl4j"   => MlBackend.Dl4j
      case "storch" => MlBackend.Storch
      case other =>
        throw new IllegalArgumentException(s"Unknown ML backend '$other'. Use dl4j or storch.")
    }

  /** Default: DL4J so existing `.model` ZIP checkpoints keep working. */
  def fromEnvOrDefault: MlBackend =
    sys.env.get("SCALPHAGO_ML_BACKEND").map(fromString).getOrElse(MlBackend.Dl4j)
}
