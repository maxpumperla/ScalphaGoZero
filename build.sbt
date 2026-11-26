organization := "org.deeplearning4j"
name := "ScalphaGoZero"
version := "1.0.1"
description := "An independent implementation of DeepMind's AlphaGoZero in Scala, using Deeplearning4J (DL4J)"
licenses += "Apache License, Version 2.0" -> url("http://www.apache.org/licenses/LICENSE-2.0.txt")

scalafmtOnCompile := false
Compile / run / connectInput := true

// Scala 2.12.18+ needed for JDK 17/21/25. Language jump to Scala 3.3 is Phase 4.
scalaVersion := "2.12.21"

ThisBuild / assemblyMergeStrategy := {
  case PathList("META-INF", "MANIFEST.MF") => MergeStrategy.discard
  case PathList("META-INF", xs @ _*)       => MergeStrategy.discard
  case "reference.conf"                   => MergeStrategy.concat
  case x if x.endsWith(".proto")          => MergeStrategy.rename
  case _                                  => MergeStrategy.first
}

// JCenter is gone; gonector is not on Maven Central — use a public JCenter mirror.
resolvers += "Aliyun Maven" at "https://maven.aliyun.com/repository/public"

// Phase 3 finding: 1.0.0-M2.1 is still the latest DL4J/ND4J release on Maven Central
// (published 2022-08). No newer stable artifact exists to upgrade to in-place.
// OpenBLAS must stay on the JavaCPP line bundled with this ND4J release (1.5.8).
// GPU (#26): swap nd4j-native for nd4j-cuda-11.6 / 12.x platform artifacts when on NVIDIA hosts.
lazy val dl4jVersion = "1.0.0-M2.1"
lazy val openblasVersion = "0.3.21-1.5.8"
lazy val nativeClassifier: String = {
  val os = sys.props("os.name").toLowerCase
  val arch = sys.props("os.arch").toLowerCase
  val isArm = arch == "aarch64" || arch == "arm64"
  if (os.contains("mac")) if (isArm) "macosx-arm64" else "macosx-x86_64"
  else if (os.contains("linux")) if (isArm) "linux-arm64" else "linux-x86_64"
  else if (os.contains("windows")) "windows-x86_64"
  else "linux-x86_64"
}
lazy val dl4j = Seq(
  "org.deeplearning4j" % "deeplearning4j-core" % dl4jVersion,
  "org.nd4j" % "nd4j-native" % dl4jVersion,
  "org.nd4j" % "nd4j-native" % dl4jVersion classifier nativeClassifier,
  "org.bytedeco" % "openblas" % openblasVersion classifier nativeClassifier
)

// Java agent needed for ObjectSizer (falls back gracefully on JDK module blocks)
enablePlugins(JavaAgent)
javaAgents += "org.spire-math" % "clouseau_2.12" % "0.2.2" % "compile;runtime"

val main = Some("org.deeplearning4j.scalphagozero.app.ScalphaGoZero")
Compile / run / mainClass := main
assembly / mainClass := main

classpathTypes += "maven-plugin"
libraryDependencies ++= Seq(
  // Stay on logback 1.2.x to avoid forcing SLF4J 2.x against DL4J's transitive SLF4J 1.7
  "ch.qos.logback" % "logback-classic" % "1.2.13",
  "org.li-soft.gonector" % "gonector" % "1.1.1", // GTP (JCenter mirror only)
  "org.spire-math" % "clouseau_2.12" % "0.2.2", // ObjectSizer
  "org.scalatest" %% "scalatest" % "3.2.20" % Test
) ++ dl4j

lazy val jvmOpenFlags = Seq(
  // Allow clouseau ObjectSizer reflective access on JDK 16+
  "--add-opens=java.base/java.util=ALL-UNNAMED",
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  // ND4J/JavaCPP native access on JDK 22+
  "--enable-native-access=ALL-UNNAMED"
)

Compile / run / fork := true
Compile / run / javaOptions ++= Seq(
  "-Xms2G",
  "-Xmx8G",
  "-Dorg.bytedeco.javacpp.maxbytes=2G",
  "-Dorg.bytedeco.javacpp.maxphysicalbytes=11G" // Xmx + maxbytes + eps
) ++ jvmOpenFlags

Test / fork := true
Test / javaOptions ++= Seq(
  "-Xms512M",
  "-Xmx2G",
  "-Dorg.bytedeco.javacpp.maxbytes=512M",
  "-Dorg.bytedeco.javacpp.maxphysicalbytes=3G"
) ++ jvmOpenFlags

pomExtra :=
  <url>https://github.com/barrybecker4/ScalphaGoZero</url>
    <scm>
      <url>git@github.com:barrybecker4/ScalphaGoZero.git</url>
      <connection>scm:git:git@github.com:barrybecker4/ScalphaGoZero.git</connection>
    </scm>
    <developers>
      <developer>
        <id>maxpumperla</id>
        <name>Max Pumperla</name>
      </developer>
      <developer>
        <id>barrybecker4</id>
        <name>Barry Becker</name>
      </developer>
    </developers>
