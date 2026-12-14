"""
ERFNet（Efficient Residual Factorized Network）完整 PyTorch 实现
作者：Eduardo Romera（2017 年 9 月）
原始实现参考：https://github.com/Eromera/erfnet_pytorch

本文件包含 ERFNet 的基础模块（下采样块、残差卷积块、上采样块）以及完整的 Encoder（编码器）和 Decoder（解码器）实现。
ERFNet 的核心思想是：
- 用“非对称卷积分解”（3×3 拆为 3×1 + 1×3）降低计算量
- 用空洞卷积（dilated convolution）扩大感受野，而不增加参数量
- 用残差连接（residual connection）提升训练稳定性
- 编码器逐步下采样提取高层语义，解码器逐步上采样恢复分辨率并输出像素级预测。
"""

import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F


class DownsamplerBlock(nn.Module):
    """
    下采样块（Downsampler Block）
    作用：将输入特征图的分辨率降低一半（H/2, W/2），同时增加通道数，用于编码器中逐步提取更高层语义。
    结构：
        - 一路用 3×3 卷积（stride=2）下采样并增加通道
        - 另一路用 MaxPool2d（stride=2）下采样保持通道
        - 将两路沿通道维度拼接（concat）
        - 可选 BatchNorm / InstanceNorm
        - 最后接 ReLU 激活
    参数：
        - ninput: 输入通道数
        - noutput: 输出通道数（拼接后的总通道数）
        - batch_norm: 是否使用批归一化
        - instance_norm: 是否使用实例归一化（与 batch_norm 互斥）
    """
    def __init__(self, ninput, noutput, batch_norm=False, instance_norm=False):
        super().__init__()

        # 卷积支路：3×3 卷积，stride=2，输出通道数 = noutput - ninput（留空间给 pool 支路）
        self.conv = nn.Conv2d(ninput, noutput - ninput,
                              (3, 3), stride=2, padding=1, bias=True)
        # 池化支路：最大池化，stride=2，通道数不变
        self.pool = nn.MaxPool2d(2, stride=2)
        self.batch_norm = batch_norm
        self.instance_norm = instance_norm
        if self.batch_norm:
            self.bn = nn.BatchNorm2d(noutput, eps=1e-3)
        if self.instance_norm:
            self.in_ = torch.nn.InstanceNorm2d(noutput)

    def forward(self, input):
        # 两路下采样后拼接
        output = torch.cat([self.conv(input), self.pool(input)], 1)
        if self.batch_norm:
            output = self.bn(output)
        if self.instance_norm:
            output = self.in_(output)
        return F.relu(output)


class non_bottleneck_1d(nn.Module):
    """
    非对称瓶颈残差块（non-bottleneck 1D factorized block）
    作用：
        - 将 3×3 卷积分解为 3×1 + 1×3，降低计算量并保持感受野
        - 使用空洞卷积（dilated convolution）在不增加参数的情况下扩大感受野
        - 采用残差连接（residual connection）提升训练稳定性
        - 可选 Dropout 提升泛化能力
    结构（两段式）：
        - 第一段：3×1 -> 1×3（无空洞）
        - 第二段：3×1 -> 1×3（带空洞，dilation 参数控制）
        - 每段后接 BN/IN + ReLU
        - 最后将输出与输入相加（残差）
    参数：
        - chann: 输入/输出通道数
        - dropprob: Dropout 概率（通常 0 或 0.03）
        - dilated: 空洞率（1 表示无空洞，2/4/8/16 等表示扩大感受野）
        - batch_norm / instance_norm: 归一化选择
    """
    def __init__(self, chann, dropprob, dilated, batch_norm=False, instance_norm=False):
        super().__init__()
        self.batch_norm = batch_norm
        self.instance_norm = instance_norm

        # 第一段：3×1 卷积（无空洞）
        self.conv3x1_1 = nn.Conv2d(
            chann, chann, (3, 1), stride=1, padding=(1, 0), bias=True)
        # 第一段：1×3 卷积（无空洞）
        self.conv1x3_1 = nn.Conv2d(
            chann, chann, (1, 3), stride=1, padding=(0, 1), bias=True)

        if self.batch_norm:
            self.bn1 = nn.BatchNorm2d(chann, eps=1e-03)
        if self.instance_norm:
            self.in1_ = torch.nn.InstanceNorm2d(chann)

        # 第二段：3×1 卷积（带空洞）
        self.conv3x1_2 = nn.Conv2d(chann, chann, (3, 1), stride=1, padding=(
            1 * dilated, 0), bias=True, dilation=(dilated, 1))
        # 第二段：1×3 卷积（带空洞）
        self.conv1x3_2 = nn.Conv2d(chann, chann, (1, 3), stride=1, padding=(
            0, 1 * dilated), bias=True, dilation=(1, dilated))

        if self.batch_norm:
            self.bn2 = nn.BatchNorm2d(chann, eps=1e-03)
        if self.instance_norm:
            self.in2_ = torch.nn.InstanceNorm2d(chann)

        self.dropout = nn.Dropout2d(dropprob)

    def forward(self, input):
        # 第一段：3×1 -> ReLU -> 1×3 -> BN/IN -> ReLU
        output = self.conv3x1_1(input)
        output = F.relu(output)
        output = self.conv1x3_1(output)
        if self.batch_norm:
            output = self.bn1(output)
        if self.instance_norm:
            output = self.in1_(output)
        output = F.relu(output)

        # 第二段：3×1 -> ReLU -> 1×3 -> BN/IN -> ReLU
        output = self.conv3x1_2(output)
        output = F.relu(output)
        output = self.conv1x3_2(output)
        if self.batch_norm:
            output = self.bn2(output)
        if self.instance_norm:
            output = self.in2_(output)

        # Dropout（若概率 > 0）
        if (self.dropout.p != 0):
            output = self.dropout(output)

        # 残差连接：将块输出与输入相加，再 ReLU
        return F.relu(output + input)  # +input = identity (residual connection)


class Encoder(nn.Module):
    """
    ERFNet 编码器（Encoder）
    作用：
        - 逐步下采样输入图像，提取高层语义特征。
        - 使用 DownsamplerBlock 降分辨率，用 non_bottleneck_1d 增加感受野并保持稳定性。
        - 最终输出一个低分辨率、高通道数的特征图，供 Decoder 使用或直接输出预测（仅编码模式）。
    结构（按代码顺序）：
        - initial_block: 3 -> 16 通道，/2 分辨率
        - DownsamplerBlock: 16 -> 64 通道，/2 分辨率
        - 5 个 non_bottleneck_1d（dilation=1，无空洞）
        - DownsamplerBlock: 64 -> 128 通道，/2 分辨率
        - 8 个 non_bottleneck_1d（dilation=2/4/8/16，扩大感受野）
        - output_conv: 128 -> num_classes（仅在 predict=True 时使用）
    参数：
        - num_classes: 最终输出类别数（用于 predict 模式）
        - batch_norm / instance_norm: 归一化选择
    """
    def __init__(self, num_classes, batch_norm=False, instance_norm=False):
        super().__init__()
        
        # 初始下采样块：输入 3 通道（RGB）-> 16 通道，分辨率 /2
        self.initial_block = DownsamplerBlock(3, 16, batch_norm, instance_norm)

        self.layers = nn.ModuleList()

        # 第二层下采样：16 -> 64 通道，分辨率 /2
        self.layers.append(DownsamplerBlock(16, 64, batch_norm, instance_norm))

        # 5 个无空洞的残差块（dilation=1），用于细化特征
        DROPOUT = 0.0  # 可改为 0.03 训练时加 dropout
        for x in range(0, 5):  # 5 times
            self.layers.append(non_bottleneck_1d(64, DROPOUT, 1, batch_norm, instance_norm))

        # 第三层下采样：64 -> 128 通道，分辨率 /2
        self.layers.append(DownsamplerBlock(64, 128, batch_norm, instance_norm))

        # 8 个带空洞的残差块（dilation=2/4/8/16），用于扩大感受野
        DROPOUT = 0.0  # 可改为 0.3 训练时加 dropout
        for x in range(0, 2):  # 2 times
            self.layers.append(non_bottleneck_1d(128, DROPOUT, 2, batch_norm, instance_norm))
            self.layers.append(non_bottleneck_1d(128, DROPOUT, 4, batch_norm, instance_norm))
            self.layers.append(non_bottleneck_1d(128, DROPOUT, 8, batch_norm, instance_norm))
            self.layers.append(non_bottleneck_1d(128, DROPOUT, 16, batch_norm, instance_norm))

        # 仅在编码器模式（predict=True）下使用：将 128 通道特征图直接映射到 num_classes
        self.output_conv = nn.Conv2d(
            128, num_classes, 1, stride=1, padding=0, bias=True)

    def forward(self, input, predict=False):
        # 初始下采样
        output = self.initial_block(input)
        # 依次通过所有残差块和下采样块
        for layer in self.layers:
            output = layer(output)
                
        # 如果 predict=True，则直接输出类别预测（通常用于仅编码模式）
        if predict:
            output = self.output_conv(output)

        return output


class UpsamplerBlock(nn.Module):
    """
    上采样块（Upsampler Block）
    作用：将低分辨率特征图上采样两倍（H×2, W×2），同时可调整通道数，用于解码器中逐步恢复分辨率。
    结构：
        - ConvTranspose2d（转置卷积）实现上采样（stride=2）
        - 可选 BatchNorm / InstanceNorm
        - 最后接 ReLU 激活
    参数：
        - ninput: 输入通道数
        - noutput: 输出通道数
        - batch_norm / instance_norm: 归一化选择
    """
    def __init__(self, ninput, noutput, batch_norm=False, instance_norm=False):
        super().__init__()
        self.batch_norm = batch_norm
        self.instance_norm = instance_norm

        # 转置卷积：实现 2 倍上采样，kernel=3，padding=1，output_padding=1 保证尺寸对齐
        self.conv = nn.ConvTranspose2d(
            ninput, noutput, 3, stride=2, padding=1, output_padding=1, bias=True)
        if self.batch_norm:
            self.bn = nn.BatchNorm2d(noutput, eps=1e-3)
        if self.instance_norm:
            self.in_ = torch.nn.InstanceNorm2d(noutput)

    def forward(self, input):
        output = self.conv(input)
        if self.batch_norm:
            output = self.bn(output)
        if self.instance_norm:
            output = self.in_(output)
        return F.relu(output)


class Decoder(nn.Module):
    """
    ERFNet 解码器（Decoder）
    作用：
        - 将编码器输出的低分辨率特征图逐步上采样，恢复到输入图像分辨率。
        - 通过 UpsamplerBlock 上采样，用 non_bottleneck_1d 细化特征。
        - 最终输出 num_classes 通道的预测图（例如 offsets/sigma/seed）。
    结构（按代码顺序）：
        - UpsamplerBlock: 128 -> 64 通道，分辨率 ×2
        - 2 个 non_bottleneck_1d（dilation=1，无空洞）
        - UpsamplerBlock: 64 -> 16 通道，分辨率 ×2
        - 2 个 non_bottleneck_1d（dilation=1，无空洞）
        - output_conv: 16 -> num_classes，再用 ConvTranspose2d ×2 分辨率
    参数：
        - num_classes: 最终输出通道数（由 BranchedERFNet 指定，如 4 或 2）
        - batch_norm / instance_norm: 归一化选择
    """
    def __init__(self, num_classes, batch_norm=False, instance_norm=False):
        super().__init__()
        
        self.layers = nn.ModuleList()

        # 第一层上采样：128 -> 64 通道，分辨率 ×2
        self.layers.append(UpsamplerBlock(128, 64, batch_norm, instance_norm))
        # 两个无空洞残差块，细化特征
        self.layers.append(non_bottleneck_1d(64, 0, 1, batch_norm, instance_norm))
        self.layers.append(non_bottleneck_1d(64, 0, 1, batch_norm, instance_norm))

        # 第二层上采样：64 -> 16 通道，分辨率 ×2
        self.layers.append(UpsamplerBlock(64, 16, batch_norm, instance_norm))
        # 两个无空洞残差块，进一步细化
        self.layers.append(non_bottleneck_1d(16, 0, 1, batch_norm, instance_norm))
        self.layers.append(non_bottleneck_1d(16, 0, 1, batch_norm, instance_norm))

        # 最终输出卷积：16 -> num_classes，再用 ConvTranspose2d ×2 分辨率，回到原图尺寸
        self.output_conv = nn.ConvTranspose2d(
            16, num_classes, 2, stride=2, padding=0, output_padding=0, bias=True)

    def forward(self, input):
        output = input
        # 依次通过所有上采样块和残差块
        for layer in self.layers:
            output = layer(output)

        # 最终输出卷积：恢复分辨率并映射到目标通道数
        output = self.output_conv(output)

        return output

# ERFNet 完整网络（单分支版本）
# 本项目中通常使用 BranchedERFNet（多分支），但此处保留原始单分支实现以供参考。

class Net(nn.Module):
    """
    ERFNet 单分支完整网络（Encoder + Decoder）
    作用：
        - 将输入图像编码后解码，输出单头预测（例如语义分割）。
        - 与 BranchedERFNet 的区别是：这里只有一个 Decoder 分支，而 BranchedERFNet 有多个分支并拼接。
    参数：
        - num_classes: 输出类别数
        - encoder: 可传入预训练的编码器（若为 None 则新建）
        - batch_norm / instance_norm: 归一化选择
    """
    def __init__(self, num_classes, encoder=None, batch_norm=False, instance_norm=False):  # use encoder to pass pretrained encoder
        super().__init__()

        if (encoder is None):
            self.encoder = Encoder(num_classes, batch_norm, instance_norm)
        else:
            self.encoder = encoder
        self.decoder = Decoder(num_classes, batch_norm, instance_norm)

    def forward(self, input, only_encode=False):
        if only_encode:
            # 仅编码模式：返回编码器输出（特征图）
            return self.encoder.forward(input, predict=True)
        else:
            # 完整前向：编码 -> 解码
            output = self.encoder(input)  # predict=False by default
            return self.decoder.forward(output)
