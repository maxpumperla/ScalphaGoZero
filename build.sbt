organization := "org.deeplearning4j"
name := "ScalphaGoZero"
version := "1.0.1"
description := "An independent implementation of DeepMind's AlphaGoZero in Scala, using Deeplearning4J (DL4J)"
licenses += "Apache License, Version 2.0" -> url("http://www.apache.org/licenses/LICENSE-2.0.txt")

scalafmtOnCompile := false
Compile / run / connectInput := true

// Scala 2.12.18+ needed for JDK 17/21; sbt 1.3 era 2.12.6 cannot read modern JDK classfiles
scalaVersion := "2.12.20"

ThisBuild / assemblyMergeStrategy := {
  case PathList("META-INF", "MANIFEST.MF") => MergeStrategy.discard
  case PathList("META-INF", xs @ _*)       => MergeStrategy.discard
  case "reference.conf"                   => MergeStrategy.concat
  case x if x.endsWith(".proto")          => MergeStrategy.rename
  case _                                  => MergeStrategy.first
}

// JCenter is gone; gonector still lives on some JCenter mirrors (e.g. Aliyun)
resolvers += "Aliyun Maven" at "https://maven.aliyun.com/repository/public"

// CPU backend with OS-specific natives.
// nd4j-native-platform does not reliably pull macosx-arm64; see DL4J issue #9860.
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

// Java agent needed for ObjectSizer
enablePlugins(JavaAgent)
javaAgents += "org.spire-math" % "clouseau_2.12" % "0.2.2" % "compile;runtime"

val main = Some("org.deeplearning4j.scalphagozero.app.ScalphaGoZero")
Compile / run / mainClass := main
assembly / mainClass := main

classpathTypes += "maven-plugin"
libraryDependencies ++= Seq(
  "ch.qos.logback" % "logback-classic" % "1.2.3",
  "org.scala-lang.modules" %% "scala-xml" % "1.2.0",
  "org.li-soft.gonector" % "gonector" % "1.1.1", // for GTP support (JCenter mirror)
  "org.spire-math" % "clouseau_2.12" % "0.2.2", // for ObjectSizer
  "org.scalatest" %% "scalatest" % "3.2.19" % Test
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
  <url>https://github.com/maxpumperla/ScalphaGoZero</url>
    <scm>
      <url>git@github.com:maxpumperla/ScalphaGoZero.git</url>
      <connection>scm:git:git@github.com:maxpumperla/ScalphaGoZero.git</connection>
    </scm>
    <developers>
      <developer>
        <id>maxpumperla</id>
        <name>Max Pumperla</name>
      </developer>
    </developers>
