"""BranchedERFNet + LocalMamba-style windowed local enhancement.

本文件 = 原版 BranchedERFNet.py（MambaVision 骨干 + 四阶段 + PPM + FPN + ERFNet 双解码器）
         + 把每个 stage 的 local 增强块替换为 LocalMamba 论文风格的多方向窗口扫描块。

整体框架保持不变：
    MambaVision 四 stage -> [每个 stage 输出接 LocalMambaStageEnhancer]
        -> lateral 1x1 -> PPM(stage4) -> FPN 自顶向下 -> 4 层拼接 fuse -> 128 通道
        -> ERFNet Decoder（geometry + seed，可选 embedding）

local 增强块按论文《LocalMamba: Visual State Space Model with Windowed Selective Scan》
（arXiv:2403.09338）与官方仓库 hunto/LocalMamba 实现：
    1. 多方向局部扫描（local_scan）：h / h_flip / v / v_flip / w2 / w2_flip / w7 / w7_flip
       —— 把 2D 特征按窗口重排成 1D 序列，窗口内 token 相邻，保留局部 2D 依赖（论文 Fig.1c）。
    2. 每个方向独立过序列 mixer（默认用 MambaVision 自带的 MambaVisionMixer 选择性扫描；
       无 SSM 环境可切 ssm_mode="conv"，用 depthwise Conv1d+SiLU 近似，对应官方 d_conv 分支）。
    3. 反向还原后再过 SCAttn（论文 Fig.3b：channel 分支 + spatial 分支，r=8）。
    4. 多方向加权融合（论文公式 5 / 官方 MultiScan）：search=True 时 8 方向 + softmax 可学习权重；
       默认 search=False 固定 4 方向，并在方向融合处使用输入相关的注意力权重。
    5. 1x1 proj + 残差（residual_scale 可调）。

依赖：仅 PyTorch。local_scan/local_reverse 为官方代码的纯 PyTorch 移植（无 triton）；
ssm_mode="mamba" 时从 mambavision.models.mamba_vision 导入 MambaVisionMixer（与项目现有
MambaVision 骨干同源，使用官方 MambaVision Python 包）。
"""
import importlib.util
import sys
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import models.erfnet as erfnet


# ============================================================
# MambaVision 各版本的核心超参数配置（与原版 BranchedERFNet.py 相同）
# ============================================================
_MAMBA_VARIANT_SPECS: Dict[str, Dict[str, object]] = {
    "mamba_vision_T": {
        "dim": 80, "in_dim": 32, "depths": (1, 3, 8, 4),
        "num_heads": (2, 4, 8, 16), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.2,
        "url": "https://huggingface.co/nvidia/MambaVision-T-1K/resolve/main/mambavision_tiny_1k.pth.tar",
    },
    "mamba_vision_T2": {
        "dim": 80, "in_dim": 32, "depths": (1, 3, 11, 4),
        "num_heads": (2, 4, 8, 16), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.2,
        "url": "https://huggingface.co/nvidia/MambaVision-T2-1K/resolve/main/mambavision_tiny2_1k.pth.tar",
    },
    "mamba_vision_S": {
        "dim": 96, "in_dim": 64, "depths": (3, 3, 7, 5),
        "num_heads": (2, 4, 8, 16), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.2,
        "url": "https://huggingface.co/nvidia/MambaVision-S-1K/resolve/main/mambavision_small_1k.pth.tar",
    },
    "mamba_vision_B": {
        "dim": 128, "in_dim": 64, "depths": (3, 3, 10, 5),
        "num_heads": (2, 4, 8, 16), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.3, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-B-1K/resolve/main/mambavision_base_1k.pth.tar",
    },
    "mamba_vision_B_21k": {
        "dim": 128, "in_dim": 64, "depths": (3, 3, 10, 5),
        "num_heads": (2, 4, 8, 16), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.3, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-B-21K/resolve/main/mambavision_base_21k.pth.tar",
    },
    "mamba_vision_L": {
        "dim": 196, "in_dim": 64, "depths": (3, 3, 10, 5),
        "num_heads": (4, 8, 16, 32), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.3, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-L-1K/resolve/main/mambavision_large_1k.pth.tar",
    },
    "mamba_vision_L_21k": {
        "dim": 196, "in_dim": 64, "depths": (3, 3, 10, 5),
        "num_heads": (4, 8, 16, 32), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.3, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-L-21K/resolve/main/mambavision_large_21k.pth.tar",
    },
    "mamba_vision_L2": {
        "dim": 196, "in_dim": 64, "depths": (3, 3, 12, 5),
        "num_heads": (4, 8, 16, 32), "window_size": (8, 8, 14, 7),
        "drop_path_rate": 0.3, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-L2-1K/resolve/main/mambavision_large2_1k.pth.tar",
    },
    "mamba_vision_L2_512_21k": {
        "dim": 196, "in_dim": 64, "depths": (3, 3, 12, 5),
        "num_heads": (4, 8, 16, 32), "window_size": (8, 8, 32, 16),
        "drop_path_rate": 0.3, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-L2-512-21K/resolve/main/mambavision_L2_21k_240m_512.pth.tar",
    },
    "mamba_vision_L3_256_21k": {
        "dim": 256, "in_dim": 64, "depths": (3, 3, 20, 10),
        "num_heads": (4, 8, 16, 32), "window_size": (8, 8, 16, 8),
        "drop_path_rate": 0.5, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-L3-256-21K/resolve/main/mambavision_L3_21k_740m_256.pth.tar",
    },
    "mamba_vision_L3_512_21k": {
        "dim": 256, "in_dim": 64, "depths": (3, 3, 20, 10),
        "num_heads": (4, 8, 16, 32), "window_size": (8, 8, 32, 16),
        "drop_path_rate": 0.5, "layer_scale": 1e-5,
        "url": "https://huggingface.co/nvidia/MambaVision-L3-512-21K/resolve/main/mambavision_L3_21k_740m_512.pth.tar",
    },
}


# ============================================================
# 窗口分区辅助（与原版相同，供 MambaVision 各 stage 展开使用）
# ============================================================
def _window_partition(x, window_size):
    b, c, h, w = x.shape
    x = x.view(b, c, h // window_size, window_size, w // window_size, window_size)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, c)


def _window_reverse(windows, window_size, h, w):
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.reshape(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(b, windows.shape[2], h, w)


# ============================================================
# 以下为 LocalMamba 风格局部增强模块（论文与官方仓库移植）
# ============================================================

# 官方搜索空间：8 个候选扫描方向（论文 4.2 节，搜索时每层选 4 个）。
ALL_SCAN_DIRECTIONS: tuple = ("h", "h_flip", "v", "v_flip", "w2", "w2_flip", "w7", "w7_flip")

# 默认逐 stage 方向配置（4 方向/stage，对齐论文 Fig.4 的搜索规律：
# 浅层高分辨率偏好小窗口 w2 抓细节，深层语义偏好大窗口 w7 / 全局 h,v）。
# 注意：这是示例配置，你可以按自己的数据集/消融需要修改，或直接开 search=True 用超网训练。
STAGE_DIRECTIONS_DEFAULT: List[tuple] = [
    ("h", "v", "w2", "w2_flip"),      # stage1：细节（小窗口 2x2）
    ("h", "h_flip", "v", "w2"),       # stage2：细节 + 全局
    ("h", "h_flip", "v", "w7"),       # stage3：语义（大窗口 7x7）
    ("h", "h_flip", "v", "v_flip"),   # stage4：全局上下文
]


def _direction_window(direction: str) -> int:
    """从方向名解析窗口大小：'w2'/'w2_flip' -> 2，'w7'/'w7_flip' -> 7。"""
    if direction.startswith("w"):
        return int(direction[1:].split("_")[0])
    raise ValueError(f"Direction {direction} is not a windowed direction.")


def local_scan_bchw(x, w, H, W, flip=False, column_first=False):
    """LocalMamba 官方 local_scan 的纯 PyTorch 移植（BCHW 输入版）。

    Input: x [B, C, H, W]，把 2D 特征按 w x w 窗口重排为 1D 序列。
    Return: [B, C, L]，窗口内 token 保持相邻（论文 Fig.1c 的核心重排）。
    """
    B, C, _, _ = x.shape
    x = x.view(B, C, H, W)
    Hg, Wg = math.ceil(H / w), math.ceil(W / w)
    if H % w != 0 or W % w != 0:
        newH, newW = Hg * w, Wg * w
        x = F.pad(x, (0, newW - W, 0, newH - H))
    if column_first:
        x = x.view(B, C, Hg, w, Wg, w).permute(0, 1, 4, 2, 5, 3).reshape(B, C, -1)
    else:
        x = x.view(B, C, Hg, w, Wg, w).permute(0, 1, 2, 4, 3, 5).reshape(B, C, -1)
    if flip:
        x = x.flip([-1])
    return x


def local_reverse(x, w, H, W, flip=False, column_first=False):
    """LocalMamba 官方 local_reverse 的纯 PyTorch 移植。

    Input: x [B, C, L]（local_scan 的输出/SSM 处理后的序列）。
    Return: [B, C, L]，还原为原展平顺序（row-major），由调用方 view 回 BCHW。
    """
    B, C, L = x.shape
    Hg, Wg = math.ceil(H / w), math.ceil(W / w)
    if flip:
        x = x.flip([-1])
    if H % w != 0 or W % w != 0:
        if column_first:
            x = x.view(B, C, Wg, Hg, w, w).permute(0, 1, 3, 5, 2, 4).reshape(B, C, Hg * w, Wg * w)
        else:
            x = x.view(B, C, Hg, Wg, w, w).permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hg * w, Wg * w)
        x = x[:, :, :H, :W].reshape(B, C, -1)
    else:
        if column_first:
            x = x.view(B, C, Wg, Hg, w, w).permute(0, 1, 3, 5, 2, 4).reshape(B, C, L)
        else:
            x = x.view(B, C, Hg, Wg, w, w).permute(0, 1, 2, 4, 3, 5).reshape(B, C, L)
    return x


class SCAttn(nn.Module):
    """空间 + 通道注意力（论文 Fig.3b；官方 BiAttn 的完整双分支版，r=8）。

    channel 分支：全局池化 -> 线性降维 -> GELU -> 线性 -> sigmoid，得到通道门。
    spatial  分支：每个 token 的局部特征 + 全局描述拼接 -> 线性 -> sigmoid，得到空间门。
    与官方代码不同点：官方 BiAttn 只保留了 channel 分支；这里按论文 Fig.3b 恢复
    spatial 分支（与你项目里 SelectiveSnapshot 版使用的 SCAttn 相同）。
    """

    def __init__(self, channels, r=8):
        super().__init__()
        hidden = max(channels // r, 1)
        self.global_reduce = nn.Linear(channels, hidden)
        self.local_reduce = nn.Linear(channels, hidden)
        self.channel_select = nn.Linear(hidden, channels)
        self.spatial_select = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        # x: [B, H, W, C]
        global_feature = F.gelu(self.global_reduce(x.mean(dim=(1, 2), keepdim=True)))
        local_feature = F.gelu(self.local_reduce(x))
        channel_gate = torch.sigmoid(self.channel_select(global_feature))
        spatial_gate = torch.sigmoid(
            self.spatial_select(torch.cat([local_feature, global_feature.expand_as(local_feature)], dim=-1))
        )
        return x * channel_gate * spatial_gate


class _DirectionMixer(nn.Module):
    """每个扫描方向独立的序列 mixer（B,C,L -> B,C,L）。

    mode="mamba"：使用 MambaVision 自带的 MambaVisionMixer（真选择性扫描 S6），
                  与项目骨干同源，使用官方 MambaVision Python 包；
    mode="conv" ：depthwise Conv1d(d_conv) + SiLU，即官方 Mamba 块里 d_conv 分支的近似，
                  纯 PyTorch 无额外依赖，便于没有 SSM 环境的机器跑通对照。
    """

    def __init__(self, channels, mode="mamba", mamba_mixer_cls=None, d_state=8, d_conv=3):
        super().__init__()
        self.mode = mode
        # 关键修复：mixer 之前必须先 LayerNorm，对齐 MambaVision Block 里 mixer(norm1(x)) 的设计。
        # 没有这一层，未归一化的 backbone 特征直接进 selective scan，dt 尺度失控，
        # hidden state 递归累积溢出 -> inf/nan -> 梯度污染权重（训练十几步后突然发散）。
        self.norm = nn.LayerNorm(channels)
        if mode == "mamba":
            if mamba_mixer_cls is None:
                raise ImportError(
                    "ssm_mode='mamba' requires MambaVisionMixer. Set `mamba_repo_root` "
                    "with a compatible mamba-ssm installation."
                )
            self.ssm = mamba_mixer_cls(d_model=channels, d_state=d_state, d_conv=d_conv, expand=1)
        else:
            self.conv = nn.Conv1d(
                channels, channels, d_conv, padding=d_conv - 1, groups=channels, bias=False
            )
            self.act = nn.SiLU()

    def forward(self, x):
        # x: [B, C, L]
        if self.mode == "mamba":
            # LayerNorm over channel dim: [B,C,L] -> [B,L,C] -> norm -> [B,L,C] -> mixer -> [B,C,L]
            x = x.transpose(1, 2)
            x = self.norm(x)
            return self.ssm(x).transpose(1, 2)
        L = x.shape[-1]
        # conv 分支也先做 channel 归一化，与 mamba 分支保持一致的数值分布
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x.transpose(1, 2)
        # 与官方一致：padding=d_conv-1 后截断到原长，保持因果性
        return self.act(self.conv(x)[:, :, :L])


class DirectionAttention(nn.Module):
    """为固定方向分支生成输入相关的融合权重。

    该模块只用于 ``local_search=False`` 的固定四方向模式：
        1. 对每个方向的特征做可学习的空间注意力池化，得到方向描述子；
        2. 用共享的小型 MLP 生成方向分数；
        3. 在方向维度做 softmax，得到每个样本自己的 a_i(X)；
        4. 按 a_i(X) 融合方向特征。

    它不搜索新的扫描方向，也不改变已有的 directions 配置。
    """

    def __init__(self, channels, hidden=None):
        super().__init__()
        hidden = max(channels // 8, 1) if hidden is None else int(hidden)
        # 对每个空间位置产生注意力分数，替代简单的空间平均池化。
        self.spatial_score = nn.Linear(channels, 1)
        # 根据每个方向的描述子产生方向级分数。
        self.direction_score = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, xs):
        """融合方向特征。

        Args:
            xs: list of tensors, each shaped [B, H, W, C].

        Returns:
            Tensor shaped [B, H, W, C].
        """
        if not xs:
            raise ValueError("DirectionAttention requires at least one direction feature.")

        descriptors = []
        for x in xs:
            B, H, W, C = x.shape
            # Learned spatial attention pooling: alpha_i(h,w) sums to 1 over H*W.
            spatial_logits = self.spatial_score(x).squeeze(-1)
            spatial_weights = torch.softmax(spatial_logits.flatten(1), dim=1).view(B, H, W, 1)
            descriptor = (x * spatial_weights).sum(dim=(1, 2))
            descriptors.append(descriptor)

        # [B, K, C] -> [B, K] direction logits -> [B, K] sample-specific weights.
        descriptors = torch.stack(descriptors, dim=1)
        direction_logits = self.direction_score(descriptors).squeeze(-1)
        direction_weights = torch.softmax(direction_logits, dim=1)

        stacked = torch.stack(xs, dim=1)  # [B, K, H, W, C]
        return (stacked * direction_weights[:, :, None, None, None]).sum(dim=1)


class MultiScan2D(nn.Module):
    """多方向扫描 / 反扫 + 融合（官方 MultiScan 的 2D 适配）。

    search=False（默认）：使用给定的 directions（4 个方向）。主增强模块会在这些
        固定方向之间使用输入相关的 DirectionAttention；本类的 _fuse 保留为等权
        求和工具函数。
    search=True：忽略 directions，使用全部 8 个候选方向，每个方向独立 LayerNorm
        （elementwise_affine=False），softmax 可学习权重融合 —— 对应论文公式 (5)
        的可微搜索超网（DARTS 风格连续松弛）。
    """

    def __init__(self, directions=None, search=False):
        super().__init__()
        self.search = search
        if search:
            self.directions = ALL_SCAN_DIRECTIONS
            # 每方向独立 LayerNorm（官方 MultiScan 用 elementwise_affine=False）；
            # 归一化维度 = 通道数 C，构造时未知，首次 forward 时按 C 延迟创建。
            self.norms = None
            self._norm_channels = None
            self.weights = nn.Parameter(1e-3 * torch.randn(len(self.directions)))
        else:
            if directions is None:
                directions = STAGE_DIRECTIONS_DEFAULT[0]
            for d in directions:
                if d not in ALL_SCAN_DIRECTIONS:
                    raise ValueError(f"Unknown scan direction: {d}")
            self.directions = list(directions)
            self.norms = None
            self.weights = None

    def _scan(self, x, direction, H, W):
        """B,C,H,W -> B,C,L"""
        B, C, _, _ = x.shape
        if direction == "h":
            return x.flatten(2)
        if direction == "h_flip":
            return x.flatten(2).flip([-1])
        if direction == "v":
            return x.permute(0, 1, 3, 2).reshape(B, C, -1)  # column-major
        if direction == "v_flip":
            return x.permute(0, 1, 3, 2).reshape(B, C, -1).flip([-1])
        if direction.startswith("w"):
            return local_scan_bchw(x, _direction_window(direction), H, W,
                                   flip=direction.endswith("flip"))
        raise RuntimeError(f"Direction {direction} not found.")

    def _reverse(self, x, direction, H, W):
        """B,C,L -> B,C,L（还原到原展平顺序）"""
        B, C, L = x.shape
        if direction == "h":
            return x
        if direction == "h_flip":
            return x.flip([-1])
        if direction == "v":
            return x.reshape(B, C, W, H).permute(0, 1, 3, 2).reshape(B, C, -1)
        if direction == "v_flip":
            return x.flip([-1]).reshape(B, C, W, H).permute(0, 1, 3, 2).reshape(B, C, -1)
        if direction.startswith("w"):
            return local_reverse(x, _direction_window(direction), H, W,
                                 flip=direction.endswith("flip"))
        raise RuntimeError(f"Direction {direction} not found.")

    def _fuse(self, xs):
        """xs: List[B, H, W, C] -> B, H, W, C"""
        if self.search:
            C = xs[0].shape[-1]
            if self.norms is None or self._norm_channels != C:
                self.norms = nn.ModuleList(
                    [nn.LayerNorm(C, elementwise_affine=False) for _ in self.directions]
                )
                self._norm_channels = C
            weights = self.weights.softmax(0)
            out = None
            for w, norm, x in zip(weights, self.norms, xs):
                y = w * norm(x)
                out = y if out is None else out + y
            return out
        out = xs[0]
        for x in xs[1:]:
            out = out + x
        return out


class LocalMambaStageEnhancer(nn.Module):
    """LocalMamba 风格单 stage 局部增强块（替换原 BranchedERFNet 的 LocalMambaEnhancer）。

    数据流（B,C,H,W -> B,C,H,W）：
        x
        -> 多方向窗口扫描（h/h_flip/v/v_flip/w2/w7 组合，每个方向得 B,C,L 序列）
        -> 每方向独立序列 mixer（MambaVisionMixer 或 Conv1d 近似）
        -> 反扫还原（B,C,L -> B,C,H,W）
        -> 每方向过 SCAttn（通道+空间门控）
        -> 方向融合（search=False 输入相关注意力 / search=True softmax 权重 + 独立 LayerNorm）
        -> 1x1 proj -> 残差（residual_scale 缩放）
    """

    def __init__(
        self,
        channels,
        directions=None,
        search=False,
        ssm_mode="mamba",
        mamba_mixer_cls=None,
        d_state=8,
        d_conv=3,
        residual_scale=0.1,
        direction_fusion="adaptive",
    ):
        super().__init__()
        self.channels = channels
        self.residual_scale = float(residual_scale)
        self.multi_scan = MultiScan2D(directions=directions, search=search)
        self.mixers = nn.ModuleList(
            [
                _DirectionMixer(
                    channels, mode=ssm_mode, mamba_mixer_cls=mamba_mixer_cls,
                    d_state=d_state, d_conv=d_conv,
                )
                for _ in self.multi_scan.directions
            ]
        )
        self.attn = SCAttn(channels, r=8)
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
        # 固定四方向模式增加输入相关的方向融合权重；搜索模式沿用原有 8 方向 Softmax。
        if direction_fusion not in {"adaptive", "fixed", "mean", "sum"} or (search and direction_fusion != "adaptive"):
            raise ValueError(f"Invalid direction fusion {direction_fusion!r} for search={search}")
        self.direction_fusion = direction_fusion
        self.fixed_direction_logits = (
            nn.Parameter(torch.zeros(len(self.multi_scan.directions))) if direction_fusion == "fixed" else None
        )
        self.direction_attn = (
            DirectionAttention(channels) if not search and direction_fusion == "adaptive" else None
        )

    def forward(self, x):
        B, C, H, W = x.shape
        dirs = self.multi_scan.directions
        # 1) 多方向扫描
        scans = [self.multi_scan._scan(x, d, H, W) for d in dirs]
        # 2) 每方向序列 mixer
        outs = [mixer(s) for mixer, s in zip(self.mixers, scans)]
        # 3) 反扫还原
        revs = [
            self.multi_scan._reverse(o, d, H, W).view(B, C, H, W)
            for o, d in zip(outs, dirs)
        ]
        # 4) 每方向 SCAttn
        attn_outs = [self.attn(r.permute(0, 2, 3, 1)) for r in revs]
        # 5) 融合
        if self.multi_scan.search:
            # search=True：保持原有 8 方向 LayerNorm + Softmax 融合。
            fused = self.multi_scan._fuse(attn_outs)  # B,H,W,C
        else:
            # search=False：固定四方向，但根据当前输入学习方向级 a_i(X)。
            if self.direction_fusion == "mean":
                fused = torch.stack(attn_outs, dim=0).mean(dim=0)
            elif self.direction_fusion == "sum":
                fused = torch.stack(attn_outs, dim=0).sum(dim=0)
            elif self.direction_fusion == "adaptive":
                fused = self.direction_attn(attn_outs)
            else:
                weights = self.fixed_direction_logits.softmax(dim=0)
                fused = sum(weight * out for weight, out in zip(weights, attn_outs))
        # 6) proj + 残差
        return x + self.residual_scale * self.proj(fused.permute(0, 3, 1, 2))


def _load_mamba_vision_class(repo_root: Optional[str] = None):
    """从本地 MambaVision 源码导入 MambaVision 骨干（与原版相同）。"""
    if repo_root:
        repo_root_path = Path(repo_root)
        package_root = repo_root_path.parent
        candidate = repo_root_path / "models" / "mamba_vision.py"
        if candidate.is_file():
            if str(package_root) not in sys.path:
                sys.path.insert(0, str(package_root))
            from mambavision.models.mamba_vision import MambaVision as mamba_vision_cls

            return mamba_vision_cls

    try:
        from mambavision.models.mamba_vision import MambaVision as mamba_vision_cls

        return mamba_vision_cls
    except Exception as exc:  # pragma: no cover - import failure is environment-specific
        raise ImportError(
            "Unable to import MambaVision. Use an upstream MambaVision checkout "
            "or install the `mambavision` package first."
        ) from exc


def _load_mamba_mixer_class(repo_root: Optional[str] = None):
    """导入 MambaVision 自带的选择性扫描 mixer（MambaVisionMixer），用于 local 增强的 SSM 分支。"""
    if repo_root:
        repo_root_path = Path(repo_root)
        package_root = repo_root_path.parent
        candidate = repo_root_path / "models" / "mamba_vision.py"
        if candidate.is_file():
            if str(package_root) not in sys.path:
                sys.path.insert(0, str(package_root))
            from mambavision.models.mamba_vision import MambaVisionMixer as mamba_mixer_cls

            return mamba_mixer_cls

    try:
        from mambavision.models.mamba_vision import MambaVisionMixer as mamba_mixer_cls

        return mamba_mixer_cls
    except Exception as exc:  # pragma: no cover
        return None  # 由 _DirectionMixer 在 mode='mamba' 时给出明确报错


# ============================================================
# MambaVision 空间编码器（四阶段 + 每 stage LocalMamba 增强 + PPM + FPN）
# ============================================================
class MambaVisionSpatialEncoder(nn.Module):
    """把 MambaVision 前端变成适配 ERFNet decoder 的 128 通道空间特征。

    与原版 BranchedERFNet.py 的差异（唯一改动点）：
        - self.local_detail 从 LocalMambaEnhancer（三分支深度卷积）换成
          LocalMambaStageEnhancer（LocalMamba 论文风格多方向窗口扫描增强）。
        - 其余（MambaVision 骨干、lateral、PPM、FPN、fuse、预训练加载）全部不变。
    """

    def __init__(
        self,
        variant="mamba_vision_B",
        pretrained=False,
        pretrained_path=None,
        mamba_repo_root=None,
        out_channels=128,
        fuse_stage="stage2",
        allow_pretrained_download=False,
        pretrained_min_match_ratio=0.9,
        local_ssm_mode="mamba",
        local_search=False,
        stage_directions=None,
        local_residual_scale=0.1,
        direction_fusion="adaptive",
        enable_directional_scan=True,
    ):
        super().__init__()

        if out_channels != 128:
            raise ValueError("Current BranchedERFNet decoders expect encoder out_channels=128.")

        if variant not in _MAMBA_VARIANT_SPECS:
            raise ValueError(f"Unknown MambaVision variant: {variant}")

        spec = dict(_MAMBA_VARIANT_SPECS[variant])
        mamba_cls = _load_mamba_vision_class(mamba_repo_root)

        self.backbone = mamba_cls(
            dim=spec["dim"],
            in_dim=spec["in_dim"],
            depths=spec["depths"],
            window_size=spec["window_size"],
            mlp_ratio=4.0,
            num_heads=spec["num_heads"],
            drop_path_rate=spec["drop_path_rate"],
            in_chans=3,
            num_classes=1000,
            layer_scale=spec.get("layer_scale", None),
        )

        self.variant = variant
        self.fuse_stage = fuse_stage
        self.pretrained_min_match_ratio = float(pretrained_min_match_ratio)
        self.allow_pretrained_download = bool(allow_pretrained_download)

        # 四个 stage 的通道数分别是 dim, 2*dim, 4*dim, 8*dim。
        self.stage_dims = [int(spec["dim"] * (2**i)) for i in range(4)]
        # [LocalMamba 改动点] 每 stage 的 local 增强：多方向窗口扫描 + SSM/Conv 混合器 + SCAttn
        if stage_directions is None:
            stage_directions = STAGE_DIRECTIONS_DEFAULT
        if len(stage_directions) != 4:
            raise ValueError("stage_directions must contain exactly 4 direction tuples.")
        mamba_mixer_cls = _load_mamba_mixer_class(mamba_repo_root) if enable_directional_scan else None
        self.local_detail = nn.ModuleList(
            [
                LocalMambaStageEnhancer(
                    channels=d,
                    directions=dirs,
                    search=local_search,
                    ssm_mode=local_ssm_mode,
                    mamba_mixer_cls=mamba_mixer_cls,
                    residual_scale=local_residual_scale,
                    direction_fusion=direction_fusion,
                )
                if enable_directional_scan else nn.Identity()
                for d, dirs in zip(self.stage_dims, stage_directions)
            ]
        )

        # lateral 用来把不同 stage 的通道统一映射到 128，便于后续做 FPN 式融合。
        self.lateral = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(stage_dim, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for stage_dim in self.stage_dims
            ]
        )

        # PPM 用在最深层 stage4 上，补充全局上下文。
        self.ppm_pool_sizes = (1, 2, 3, 6)
        self.ppm_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_size),
                    nn.Conv2d(out_channels, out_channels // 4, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels // 4),
                    nn.ReLU(inplace=True),
                )
                for pool_size in self.ppm_pool_sizes
            ]
        )
        self.ppm_bottleneck = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # FPN 各层平滑卷积：先自顶向下融合，再做 3x3 细化。
        self.fpn_smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(4)
            ]
        )

        # 最终把多尺度特征融合回单尺度 128 通道特征图，供后面的 ERFNet decoder 使用。
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        if pretrained:
            self.load_pretrained(
                pretrained_path=pretrained_path,
                url=spec.get("url"),
                allow_download=self.allow_pretrained_download,
            )

    def load_pretrained(self, pretrained_path=None, url=None, allow_download=False):
        # 与原版相同：只加载 MambaVision 骨干权重；local 增强是随机初始化的新参数，
        # strict=False 会自动跳过，不影响预训练加载。
        if pretrained_path is not None:
            checkpoint_path = Path(pretrained_path).expanduser()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"[MambaVision] pretrained checkpoint not found: {checkpoint_path}"
                )
            print(f"[MambaVision] Loading pretrained weights from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        elif allow_download and url:
            print(f"[MambaVision] Downloading pretrained weights from: {url}")
            checkpoint = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=True)
        else:
            raise ValueError(
                "MambaVision pretrained=True requires a local pretrained_path; "
                "automatic download is disabled."
            )

        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        else:
            state_dict = checkpoint
        if not isinstance(state_dict, dict):
            raise TypeError("MambaVision checkpoint does not contain a state dictionary.")

        cleaned = {}
        for key, value in state_dict.items():
            new_key = key
            for prefix in ("module.", "model.", "backbone.", "encoder."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
            if new_key.startswith(("head.", "classifier.")):
                continue
            cleaned[new_key] = value

        backbone_state = self.backbone.state_dict()
        matched = {
            key: value
            for key, value in cleaned.items()
            if key in backbone_state and backbone_state[key].shape == value.shape
        }
        match_ratio = len(matched) / max(1, len(backbone_state))
        print(
            f"[MambaVision] matched {len(matched)}/{len(backbone_state)} "
            f"backbone tensors ({match_ratio:.1%})"
        )
        if match_ratio < self.pretrained_min_match_ratio:
            raise RuntimeError(
                f"MambaVision pretrained match ratio {match_ratio:.1%} is below "
                f"the required {self.pretrained_min_match_ratio:.1%}."
            )
        missing, unexpected = self.backbone.load_state_dict(matched, strict=False)
        if missing:
            print(f"[MambaVision] missing backbone tensors: {len(missing)}")
        if unexpected:
            print(f"[MambaVision] unexpected checkpoint tensors: {len(unexpected)}")

    def _forward_backbone_features(self, x):
        # 与原版相同：手动展开 backbone 拿四 stage 二维特征；每个 stage 输出过 local 增强。
        x = self.backbone.patch_embed(x)
        features = []

        for level in self.backbone.levels:
            _, _, h, w = x.shape
            if getattr(level, "transformer_block", False):
                pad_r = (level.window_size - w % level.window_size) % level.window_size
                pad_b = (level.window_size - h % level.window_size) % level.window_size
                if pad_r > 0 or pad_b > 0:
                    x = F.pad(x, (0, pad_r, 0, pad_b))
                    _, _, hp, wp = x.shape
                else:
                    hp, wp = h, w
                x = _window_partition(x, level.window_size)

            for blk in level.blocks:
                x = blk(x)

            if getattr(level, "transformer_block", False):
                x = _window_reverse(x, level.window_size, hp, wp)
                if pad_r > 0 or pad_b > 0:
                    x = x[:, :, :h, :w].contiguous()

            features.append(self.local_detail[len(features)](x))
            if level.downsample is not None:
                x = level.downsample(x)

        return features

    def forward(self, x, predict=False):
        # 与原版相同：Stage4 过 PPM 补全局上下文，然后自顶向下 FPN，最后 4 层拼接 fuse。
        features = self._forward_backbone_features(x)
        c1, c2, c3, c4 = features
        # 1) 最深层：C4 -> PPM -> P4
        p4 = self.lateral[3](c4)
        ppm_outs = [p4]
        for branch in self.ppm_branches:
            ppm_feat = branch(p4)
            ppm_feat = F.interpolate(ppm_feat, size=p4.shape[-2:], mode="bilinear", align_corners=False)
            ppm_outs.append(ppm_feat)
        p4 = self.ppm_bottleneck(torch.cat(ppm_outs, dim=1))
        p4 = self.fpn_smooth[3](p4)

        # 2) 自顶向下：P3 = lateral(C3) + up(P4)
        p3 = self.lateral[2](c3)
        p3 = p3 + F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.fpn_smooth[2](p3)

        # 3) P2 = lateral(C2) + up(P3)
        p2 = self.lateral[1](c2)
        p2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.fpn_smooth[1](p2)

        # 4) P1 = lateral(C1) + up(P2)
        p1 = self.lateral[0](c1)
        p1 = p1 + F.interpolate(p2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.fpn_smooth[0](p1)

        # 5) 把所有层对齐到 P2 的尺度再融合（兼容原 ERFNet decoder）。
        target_size = p2.shape[-2:]
        p1 = F.interpolate(p1, size=target_size, mode="bilinear", align_corners=False)
        p3 = F.interpolate(p3, size=target_size, mode="bilinear", align_corners=False)
        p4 = F.interpolate(p4, size=target_size, mode="bilinear", align_corners=False)

        fused = torch.cat([p1, p2, p3, p4], dim=1)
        fused = self.fuse(fused)
        return fused


# ============================================================
# 以下与原版 BranchedERFNet.py 完全相同（decoder / 主模型）
# ============================================================
class GeometryEmbeddingDecoder(nn.Module):
    """geometry decoder + embedding head，共享解码特征。"""

    def __init__(self, geometry_channels, embedding_dim=0, batch_norm=True, instance_norm=False):
        super().__init__()
        base_decoder = erfnet.Decoder(geometry_channels, batch_norm, instance_norm)
        self.layers = base_decoder.layers
        self.geometry_head = base_decoder.output_conv
        self.embedding_head = None
        if embedding_dim > 0:
            self.embedding_head = nn.ConvTranspose2d(
                16, embedding_dim, 2, stride=2, padding=0, output_padding=0, bias=True
            )

    def forward(self, encoder_features):
        shared_features = encoder_features
        for layer in self.layers:
            shared_features = layer(shared_features)
        geometry = self.geometry_head(shared_features)
        embedding = self.embedding_head(shared_features) if self.embedding_head is not None else None
        return geometry, embedding


class BranchedERFNet(nn.Module):
    def __init__(
        self,
        num_classes,
        encoder=None,
        batch_norm=True,
        instance_norm=False,
        encoder_type="erfnet",
        mamba_variant="mamba_vision_B",
        mamba_pretrained=False,
        mamba_pretrained_path=None,
        mamba_repo_root=None,
        mamba_fuse_stage="stage2",
        mamba_allow_pretrained_download=False,
        mamba_pretrained_min_match_ratio=0.9,
        # ---- LocalMamba 局部增强参数（新增） ----
        local_ssm_mode="mamba",        # "mamba" 用 MambaVisionMixer；"conv" 用 Conv1d 近似
        local_search=False,            # True = 8 方向可微搜索；False = 固定 4 方向 + 输入相关方向注意力
        stage_directions=None,         # 逐 stage 方向配置；None 用默认 STAGE_DIRECTIONS_DEFAULT
        direction_fusion="adaptive",
        local_residual_scale=0.1,      # 增强块残差缩放
        enable_directional_scan=True,
    ):
        # encoder_type="mamba" 时，用 MambaVision 前端替代 ERFNet encoder。
        super().__init__()

        print(f"Creating single-plant branched erfnet with {num_classes} classes")
        assert not (batch_norm and instance_norm)

        if encoder is None:
            if encoder_type == "mamba":
                self.encoder = MambaVisionSpatialEncoder(
                    variant=mamba_variant,
                    pretrained=mamba_pretrained,
                    pretrained_path=mamba_pretrained_path,
                    mamba_repo_root=mamba_repo_root,
                    out_channels=128,
                    fuse_stage=mamba_fuse_stage,
                    allow_pretrained_download=mamba_allow_pretrained_download,
                    pretrained_min_match_ratio=mamba_pretrained_min_match_ratio,
                    local_ssm_mode=local_ssm_mode,
                    local_search=local_search,
                    stage_directions=stage_directions,
                    local_residual_scale=local_residual_scale,
                    direction_fusion=direction_fusion,
                    enable_directional_scan=enable_directional_scan,
                )
            else:
                # 默认仍然保留原来的 ERFNet encoder，方便你做对照实验。
                geometry_seed_channels = (
                    sum(num_classes[:2]) if len(num_classes) >= 2 else sum(num_classes)
                )
                self.encoder = erfnet.Encoder(geometry_seed_channels, batch_norm, instance_norm)
        else:
            self.encoder = encoder

        self.decoders = nn.ModuleList()

        embedding_dim = num_classes[2] if len(num_classes) >= 3 else 0
        if embedding_dim > 0:
            self.decoders.append(
                GeometryEmbeddingDecoder(
                    geometry_channels=num_classes[0],
                    embedding_dim=embedding_dim,
                    batch_norm=batch_norm,
                    instance_norm=instance_norm,
                )
            )
        else:
            self.decoders.append(erfnet.Decoder(num_classes[0], batch_norm, instance_norm))

        if len(num_classes) >= 2:
            self.decoders.append(erfnet.Decoder(num_classes[1], batch_norm, instance_norm))

    def init_output(self, n_sigma=1, embedding_dim=0):
        """初始化各 decoder 最后一层偏置/权重（与原版相同，后端 loss 无需改动）。"""
        with torch.no_grad():
            decoder0 = self.decoders[0]
            if isinstance(decoder0, GeometryEmbeddingDecoder):
                geometry_head = decoder0.geometry_head
                metric_head = decoder0.embedding_head
            else:
                geometry_head = decoder0.output_conv
                metric_head = None

            seed_head = self.decoders[1].output_conv if len(self.decoders) > 1 else None

            geometry_head.weight[:, 0:2, :, :].fill_(0)
            geometry_head.bias[0:2].fill_(0)

            geometry_head.weight[:, 2 : 2 + n_sigma, :, :].fill_(0)
            geometry_head.bias[2 : 2 + n_sigma].fill_(0.75)

            if seed_head is not None:
                seed_head.weight.fill_(0)
                seed_head.bias.fill_(0)

            if metric_head is not None and embedding_dim > 0:
                metric_head.weight.normal_(0, 0.01)
                metric_head.bias.zero_()

    def forward(self, input, only_encode=False):
        if only_encode:
            return self.encoder.forward(input, predict=True)

        encoder_features = self.encoder(input)

        decoder0 = self.decoders[0]
        if isinstance(decoder0, GeometryEmbeddingDecoder):
            geometry, embedding = decoder0(encoder_features)
        else:
            geometry = decoder0(encoder_features)
            embedding = None

        seed = self.decoders[1](encoder_features) if len(self.decoders) > 1 else None

        parts = [geometry]
        if seed is not None:
            parts.append(seed)
        if embedding is not None:
            parts.append(embedding)
        prediction = torch.cat(parts, 1)
        return prediction
