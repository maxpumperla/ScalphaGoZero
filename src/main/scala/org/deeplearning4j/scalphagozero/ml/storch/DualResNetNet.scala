package org.deeplearning4j.scalphagozero.ml.storch

import torch.{Default, Float32, Tensor}
import torch.nn
import torch.nn.functional as F
import torch.nn.modules.Module

import scala.collection.mutable.ArrayBuffer

/**
  * AlphaGo Zero dual residual network (policy + value heads).
  * Channel width matches the historical DL4J builder (256).
  */
final class DualResNetNet(
    val planes: Int,
    val boardSize: Int,
    val blocks: Int,
    val channels: Int = 256
)(using Default[Float32])
    extends Module {

  private val numMoves: Int = boardSize * boardSize + 1

  private val stemConv = register(nn.Conv2d(planes, channels, kernel_size = 3, stride = 1, padding = 1, bias = false))
  private val stemBn = register(nn.BatchNorm2d(channels))

  // Eager construction keeps strong refs across register_module JNI calls.
  private val residualBlocks: IndexedSeq[ResidualBlock] = {
    val buf = ArrayBuffer.empty[ResidualBlock]
    var i = 0
    while (i < blocks) {
      val block = new ResidualBlock(channels)
      val _ = register(block, s"res_$i")
      buf += block
      i += 1
    }
    buf.toIndexedSeq
  }

  // Policy head: 256 → 2 planes → dense (S*S+1)
  private val policyConv = register(nn.Conv2d(channels, 2, kernel_size = 3, stride = 1, padding = 1, bias = false))
  private val policyBn = register(nn.BatchNorm2d(2))
  private val policyFc = register(nn.Linear(2 * boardSize * boardSize, numMoves))

  // Value head: 256 → 1 plane → dense 256 → 1 (tanh applied outside → [-1, 1])
  private val valueConv = register(nn.Conv2d(channels, 1, kernel_size = 1, stride = 1, padding = 0, bias = false))
  private val valueBn = register(nn.BatchNorm2d(1))
  private val valueFc1 = register(nn.Linear(boardSize * boardSize, channels))
  private val valueFc2 = register(nn.Linear(channels, 1))

  /** @return (policyLogits [N,numMoves], valueLogits [N,1] before tanh) */
  def forward(x: Tensor[Float32]): (Tensor[Float32], Tensor[Float32]) = {
    var h = F.relu(stemBn(stemConv(x)))
    residualBlocks.foreach { b =>
      h = b(h)
    }

    var p = F.relu(policyBn(policyConv(h)))
    p = p.view(-1, 2 * boardSize * boardSize)
    val policyLogits = policyFc(p)

    var v = F.relu(valueBn(valueConv(h)))
    v = v.view(-1, boardSize * boardSize)
    v = F.relu(valueFc1(v))
    val valueLogits = valueFc2(v)
    (policyLogits, valueLogits)
  }
}

final class ResidualBlock(channels: Int)(using Default[Float32]) extends Module {
  // Construct children fully before register_module so Scala keeps strong refs across the JNI call.
  private val c1 = nn.Conv2d(channels, channels, kernel_size = 3, stride = 1, padding = 1, bias = false)
  private val b1 = nn.BatchNorm2d(channels)
  private val c2 = nn.Conv2d(channels, channels, kernel_size = 3, stride = 1, padding = 1, bias = false)
  private val b2 = nn.BatchNorm2d(channels)

  private val conv1 = register(c1)
  private val bn1 = register(b1)
  private val conv2 = register(c2)
  private val bn2 = register(b2)

  def apply(x: Tensor[Float32]): Tensor[Float32] = {
    val y = bn2(conv2(F.relu(bn1(conv1(x)))))
    F.relu(x + y)
  }
}
