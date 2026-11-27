organization := "org.deeplearning4j"
name := "ScalphaGoZero"
version := "1.2.0"
description := "An independent implementation of DeepMind's AlphaGoZero in Scala (PolicyValueModel; Storch default backend)"
licenses += "Apache License, Version 2.0" -> url("http://www.apache.org/licenses/LICENSE-2.0.txt")

scalafmtOnCompile := false
Compile / run / connectInput := true

// Storch (storch_core 0.7.6) ships TASTy from Scala 3.6.x — must use >= 3.6.4 (3.3 LTS cannot read it).
scalaVersion := "3.6.4"

// Keep JavaCPP pom.properties so Loader can resolve org.bytedeco:* versions in the fat jar.
// Keep Log4j2 plugin cache so log4j-core initializes (otherwise StatusLogger ERROR on startup).
ThisBuild / assemblyMergeStrategy := {
  case PathList("META-INF", "MANIFEST.MF") => MergeStrategy.discard
  case PathList("META-INF", "maven", xs @ _*) if xs.lastOption.contains("pom.properties") =>
    MergeStrategy.first
  case PathList("META-INF", "services", _*) => MergeStrategy.filterDistinctLines
  case PathList("META-INF", "org", "apache", "logging", "log4j", "core", "config", "plugins", "Log4j2Plugins.dat") =>
    MergeStrategy.concat
  case PathList("META-INF", xs @ _*) => MergeStrategy.discard
  case "reference.conf"              => MergeStrategy.concat
  case x if x.endsWith(".proto")     => MergeStrategy.rename
  case _                             => MergeStrategy.first
}

// JCenter is gone; gonector is not on Maven Central — use a public JCenter mirror.
resolvers += "Aliyun Maven" at "https://maven.aliyun.com/repository/public"

// Phase 5/6: Storch (Maven Central publish of the storch.dev lineage) + LibTorch natives.
// Official `dev.storch` snapshots are no longer resolvable; `io.github.mullerhai:storch_core`
// is the published artifact (same torch.* API, JavaCPP 1.5.12). DL4J/ND4J removed from the
// main runtime classpath (JavaCPP 1.5.8 clash).
lazy val storchVersion = "0.7.6-1.5.12"
lazy val pytorchVersion = "2.7.1-1.5.12"
lazy val openblasTorchVersion = "0.3.30-1.5.12"
lazy val nativeClassifier: String = {
  val os = sys.props("os.name").toLowerCase
  val arch = sys.props("os.arch").toLowerCase
  val isArm = arch == "aarch64" || arch == "arm64"
  if (os.contains("mac")) if (isArm) "macosx-arm64" else "macosx-x86_64"
  else if (os.contains("linux")) if (isArm) "linux-arm64" else "linux-x86_64"
  else if (os.contains("windows")) "windows-x86_64"
  else "linux-x86_64"
}
lazy val storch = Seq(
  "io.github.mullerhai" %% "storch_core" % storchVersion,
  "org.bytedeco" % "pytorch" % pytorchVersion,
  "org.bytedeco" % "pytorch" % pytorchVersion classifier nativeClassifier,
  "org.bytedeco" % "openblas" % openblasTorchVersion classifier nativeClassifier
)

val main = Some("org.deeplearning4j.scalphagozero.app.ScalphaGoZero")
Compile / run / mainClass := main
assembly / mainClass := main

classpathTypes += "maven-plugin"
libraryDependencies ++= Seq(
  "ch.qos.logback" % "logback-classic" % "1.2.13",
  "org.li-soft.gonector" % "gonector" % "1.1.1",
  "org.scalatest" %% "scalatest" % "3.2.18" % Test
) ++ storch

lazy val jvmOpenFlags = Seq(
  "--add-opens=java.base/java.util=ALL-UNNAMED",
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  "--enable-native-access=ALL-UNNAMED"
)

Compile / run / fork := true
Compile / run / javaOptions ++= Seq(
  // Overnight / 9x9 self-play: generous heap + native budget on 48G hosts.
  "-Xms4G",
  "-Xmx16G",
  "-Dorg.bytedeco.javacpp.nopointergc=true",
  "-Dorg.bytedeco.javacpp.maxbytes=8G",
  "-Dorg.bytedeco.javacpp.maxphysicalbytes=24G"
) ++ jvmOpenFlags

Test / fork := true
Test / parallelExecution := false
Global / concurrentRestrictions += Tags.limit(Tags.Test, 1)
Test / javaOptions ++= Seq(
  "-Xms512M",
  "-Xmx4G",
  // Dual-ResNet (256-ch) .storch loads are multi-hundred-MB native; keep headroom for GTP suite.
  "-Dorg.bytedeco.javacpp.maxbytes=2G",
  "-Dorg.bytedeco.javacpp.maxphysicalbytes=6G",
  // Avoid JavaCPP Pointer GC racing LibTorch during long suites (SIGSEGV in libjnitorch).
  "-Dorg.bytedeco.javacpp.nopointergc=true"
) ++ jvmOpenFlags

import org.typelevel.scalacoptions.ScalacOptions
Test / tpolecatExcludeOptions += ScalacOptions.warnNonUnitStatement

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
