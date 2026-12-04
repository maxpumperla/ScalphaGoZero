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
lazy val cudaVersion = "12.9-9.10-1.5.12"
lazy val hostOs: String = sys.props("os.name").toLowerCase
lazy val nativeClassifier: String = {
  val arch = sys.props("os.arch").toLowerCase
  val isArm = arch == "aarch64" || arch == "arm64"
  if (hostOs.contains("mac")) if (isArm) "macosx-arm64" else "macosx-x86_64"
  else if (hostOs.contains("linux")) if (isArm) "linux-arm64" else "linux-x86_64"
  else if (hostOs.contains("windows")) "windows-x86_64"
  else "linux-x86_64"
}
// The -gpu jar is a full LibTorch (torch_cpu and torch_cuda). Do not also load the host jar.
// Mac and default test stay on the host classifier.
lazy val useCuda: Boolean =
  sys.props.get("scalphago.cuda").contains("true") && !hostOs.contains("mac")
lazy val pytorchNative: ModuleID =
  "org.bytedeco" % "pytorch" % pytorchVersion classifier (
    if (useCuda) nativeClassifier + "-gpu" else nativeClassifier
  )
lazy val cudaNatives: Seq[ModuleID] =
  if (!useCuda) Seq.empty
  else {
    val withHost = Seq(
      "cuda-redist",
      "cuda-redist-cublas",
      "cuda-redist-cudnn",
      "cuda-redist-cusolver",
      "cuda-redist-cusparse"
    ).map(artifact => "org.bytedeco" % artifact % cudaVersion classifier nativeClassifier)
    Seq(
      "org.bytedeco" % "cuda" % cudaVersion,
      "org.bytedeco" % "cuda" % cudaVersion classifier nativeClassifier
    ) ++ withHost
  }
lazy val storch = Seq(
  // storch_core pins the host pytorch classifier. Drop it and add the one selected above.
  ("io.github.mullerhai" %% "storch_core" % storchVersion).exclude("org.bytedeco", "pytorch"),
  "org.bytedeco" % "pytorch" % pytorchVersion,
  pytorchNative,
  "org.bytedeco" % "openblas" % openblasTorchVersion classifier nativeClassifier
) ++ cudaNatives

val main = Some("org.deeplearning4j.scalphagozero.app.ScalphaGoZero")
Compile / run / mainClass := main
assembly / mainClass := main

classpathTypes += "maven-plugin"
libraryDependencies ++= Seq(
  "ch.qos.logback" % "logback-classic" % "1.2.13",
  "org.li-soft.gonector" % "gonector" % "1.1.1",
  "org.scalatest" %% "scalatest" % "3.2.18" % Test
) ++ storch

// JavaCPP otherwise extracts the host classifier from its cache and never opens the -gpu jar.
lazy val cudaLoaderFlags: Seq[String] =
  if (!useCuda) Seq.empty
  else
    Seq(
      "-Dorg.bytedeco.javacpp.platform.extension=-gpu",
      "-Dorg.bytedeco.javacpp.cachedir=target/javacpp-cuda"
    )

// Temurin 21.0.10's C1 compiler access-violates in jvm.dll while compiling
// storch / JavaCPP methods (Tensor.fromNative, ClassProperties.addAll, …).
// Oracle JDK 17.0.6 is installed on this Windows box; fork the app onto it.
// Override with SCALPHAGO_JAVA_HOME. Missing directory keeps sbt's own JVM.
lazy val forkJavaHome: Option[File] = {
  val candidate = sys.env.get("SCALPHAGO_JAVA_HOME") match {
    case Some(path) => file(path)
    case None       => file("E:/apps/Java/jdk-17")
  }
  if (candidate.exists) Some(candidate) else None
}

lazy val jvmOpenFlags = Seq(
  "--add-opens=java.base/java.util=ALL-UNNAMED",
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  "--enable-native-access=ALL-UNNAMED"
)

Compile / run / fork := true
Compile / run / javaHome := forkJavaHome
Compile / run / javaOptions ++= Seq(
  // Overnight / 9x9 self-play: generous heap + native budget on 48G hosts.
  "-Xms4G",
  "-Xmx16G",
  "-Dorg.bytedeco.javacpp.nopointergc=true",
  "-Dorg.bytedeco.javacpp.maxbytes=8G",
  "-Dorg.bytedeco.javacpp.maxphysicalbytes=24G"
) ++ jvmOpenFlags ++ cudaLoaderFlags ++ (
  // Temurin 21.0.10 access-violates in jvm.dll while compiling the checkpoint load.
  if (sys.env.get("SCALPHAGO_XINT").contains("1")) Seq("-Xint") else Nil
)

// Soft coverage only — no coverageMinimum / failOnMinimum (see docs/testing.md).

Test / fork := true
Test / javaHome := forkJavaHome
Test / parallelExecution := false
Global / concurrentRestrictions += Tags.limit(Tags.Test, 1)
Test / javaOptions ++= Seq(
  "-Xms512M",
  "-Xmx4G",
  // CUDA redist plus a few 256-channel nets exceed the CPU suite's 2G native cap and then
  // JavaCPP corrupts the heap. Give the GPU suite the same native budget as run.
  if (useCuda) "-Dorg.bytedeco.javacpp.maxbytes=8G" else "-Dorg.bytedeco.javacpp.maxbytes=2G",
  if (useCuda) "-Dorg.bytedeco.javacpp.maxphysicalbytes=16G" else "-Dorg.bytedeco.javacpp.maxphysicalbytes=6G",
  // Avoid JavaCPP Pointer GC racing LibTorch during long suites (SIGSEGV in libjnitorch).
  "-Dorg.bytedeco.javacpp.nopointergc=true"
) ++ jvmOpenFlags ++ cudaLoaderFlags

// GitHub Actions Linux aborts in DualResNet/LibTorch init with
// "malloc(): unaligned tcache chunk detected", then sbt hangs on the dead fork.
// Skip suites that construct/load Storch models unless SCALPHAGO_NATIVE_TESTS=true.
lazy val ciSkipNativeTests: Boolean =
  sys.env.contains("CI") && !sys.env.get("SCALPHAGO_NATIVE_TESTS").contains("true")
lazy val nativeTestNameHints: Seq[String] = Seq(
  ".integration.",
  "Storch",
  "PolicyValueModelsTest",
  "ScalphaGoEngineTest",
  "ZeroAgentTest",
  "ZeroTreeNodeCreatorTest",
  "ZeroSimulationTest",
  "MonteCarloPlayerTest",
  "AgzFidelityTest"
)
Test / testOptions ++= {
  if (!ciSkipNativeTests) Seq.empty
  else
    Seq(Tests.Filter { name =>
      !nativeTestNameHints.exists(h => name.contains(h))
    })
}

import org.typelevel.scalacoptions.ScalacOptions
Test / tpolecatExcludeOptions += ScalacOptions.warnNonUnitStatement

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
      <developer>
        <id>barrybecker4</id>
        <name>Barry Becker</name>
      </developer>
    </developers>
