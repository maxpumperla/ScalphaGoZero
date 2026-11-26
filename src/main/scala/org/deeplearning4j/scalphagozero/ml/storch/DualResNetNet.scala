package org.deeplearning4j.scalphagozero.ml.storch

import torch.{Default, Float32, Tensor}
import torch.nn
import torch.nn.functional as F
import torch.nn.modules.Module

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

  private val residualBlocks: IndexedSeq[ResidualBlock] =
    IndexedSeq.tabulate(blocks)(i => register(new ResidualBlock(channels), s"res_$i"))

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
  private val conv1 = register(nn.Conv2d(channels, channels, kernel_size = 3, stride = 1, padding = 1, bias = false))
  private val bn1 = register(nn.BatchNorm2d(channels))
  private val conv2 = register(nn.Conv2d(channels, channels, kernel_size = 3, stride = 1, padding = 1, bias = false))
  private val bn2 = register(nn.BatchNorm2d(channels))

  def apply(x: Tensor[Float32]): Tensor[Float32] = {
    val y = bn2(conv2(F.relu(bn1(conv1(x)))))
    F.relu(x + y)
  }
}
