"""叶片级判别式嵌入损失。

当前版本把判别目标拆成四部分：
1. 前景实例内的 embedding 对齐到各自叶片中心；
2. 背景点对齐到背景中心；
3. 叶片内部方差项，约束同一叶片内点不要离中心太远；
4. 叶片中心间的距离项，约束不同叶片彼此分开。

其中前景对齐改成“每个叶片单独求均值中心”，不再使用全局前景模板。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscriminativeLoss(nn.Module):
    """叶片级 discriminative loss。"""

    def __init__(
        self,
        delta_d=1.5,
        delta_v=0.5,
        alpha=0.5,
        beta=0.1,
        w_v=0.1,
        w_d=1.0,
        margin=0.2,
        reduction="mean",
    ):
        super().__init__()
        if reduction not in ("none", "mean", "sum"):
            raise ValueError("reduction must be one of: 'none', 'mean', 'sum'")
        self.delta_d = float(delta_d)
        self.delta_v = float(delta_v)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.w_v = float(w_v)
        self.w_d = float(w_d)
        self.margin = float(margin)
        self.reduction = reduction

    def forward(self, embedded, masks, size, fg_mask=None):
        """Args:
        embedded: [B, N, D] 或 [B, D, H, W]。
        masks: [B, N, K]，每列对应一片叶子。
        size: [B]，每张图真实叶片数。
        fg_mask: [B, N] 前景掩码，背景对齐会用到；可选。
        """
        if embedded.dim() == 4:
            embedded = embedded.permute(0, 2, 3, 1).reshape(embedded.size(0), -1, embedded.size(1))

        if masks.dim() == 4:
            masks = masks.squeeze(1)
        if masks.dim() != 3:
            raise ValueError(f"masks must be [B, N, K] after flattening, got {tuple(masks.shape)}")

        if size.dim() == 0:
            size = size.unsqueeze(0)
        size = size.reshape(-1).long()

        if embedded.dim() != 3:
            raise ValueError(f"embedded must be [B, N, D] or [B, D, H, W], got {tuple(embedded.shape)}")
        if masks.size(0) != embedded.size(0) or masks.size(1) != embedded.size(1):
            raise ValueError(
                f"masks and embedded pixel count mismatch: masks={tuple(masks.shape)}, embedded={tuple(embedded.shape)}"
            )
        if size.size(0) != embedded.size(0):
            raise ValueError(f"size batch mismatch: size={tuple(size.shape)}, embedded={tuple(embedded.shape)}")

        if fg_mask is not None:
            if fg_mask.dim() == 4:
                fg_mask = fg_mask.squeeze(1)
            fg_mask = fg_mask.reshape(fg_mask.size(0), -1).bool()
            if fg_mask.size(0) != embedded.size(0) or fg_mask.size(1) != embedded.size(1):
                raise ValueError(
                    f"fg_mask and embedded pixel count mismatch: fg_mask={tuple(fg_mask.shape)}, embedded={tuple(embedded.shape)}"
                )

        per_sample = []
        for i in range(embedded.size(0)):
            per_sample.append(
                self._single_image_loss(
                    embedded[i],
                    masks[i],
                    int(size[i].item()),
                    None if fg_mask is None else fg_mask[i],
                )
            )

        loss = torch.stack(per_sample)
        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return loss.sum()
        return loss.mean()

    def _single_image_loss(self, feats, masks, n, fg_mask=None):
        if n <= 0:
            return feats.new_tensor(0.0)

        inst_masks = masks[:, :n]
        centroids = self._centroids(feats, inst_masks, n)

        fg_align = feats.new_tensor(0.0)
        bg_align = feats.new_tensor(0.0)
        var_loss = feats.new_tensor(0.0)
        dist_loss = feats.new_tensor(0.0)

        if fg_mask is None:
            fg_mask = inst_masks.sum(dim=1) > 0.5
        else:
            fg_mask = fg_mask.bool()
        bg_selector = ~fg_mask
        bg_points = feats[bg_selector]
        if bg_points.numel() > 0:
            bg_align = self._template_alignment_loss(bg_points)

        valid_inst = 0
        for k in range(n):
            sel = inst_masks[:, k] > 0.5
            if int(sel.sum().item()) == 0:
                continue

            pts = feats[sel]
            center = centroids[k : k + 1]
            fg_align = fg_align + self._template_alignment_loss(pts, center)
            var_loss = var_loss + self._variance_loss(pts, center.squeeze(0))
            valid_inst += 1

        if valid_inst > 0:
            fg_align = fg_align / valid_inst
            var_loss = var_loss / valid_inst
        else:
            fg_align = feats.new_tensor(0.0)
            var_loss = feats.new_tensor(0.0)

        dist_loss = self._distance_loss(centroids, n)
        loss = self.alpha * fg_align + self.beta * bg_align + self.w_v * var_loss + self.w_d * dist_loss
        return loss

    def _centroids(self, embedded, masks, size):
        """按 GT 实例 mask 求每片叶的嵌入均值中心 mu_k。"""
        embedding_size = embedded.size(1)
        centroids = embedded.new_zeros(size, embedding_size)

        for k in range(size):
            w = masks[:, k]
            cnt = w.sum().clamp(min=1e-6)
            centroids[k] = (embedded * w.unsqueeze(1)).sum(0) / cnt
        return centroids

    def _template_alignment_loss(self, points, center=None):
        """Cosine hinge 对齐。

        - center=None：用 points 自身均值作为模板，适合背景点。
        - center!=None：用指定中心作为模板，适合单个叶片。
        """
        points = F.normalize(points, p=2, dim=1, eps=1e-6)
        if center is None:
            center = points.mean(dim=0, keepdim=True)
        center = F.normalize(center, p=2, dim=1, eps=1e-6)
        similarity = torch.sum(points * center, dim=1)
        penalty = torch.clamp(self.margin - similarity, min=0.0) ** 2
        return penalty.mean()

    def _variance_loss(self, points, center):
        """叶片内部方差项：点到中心的距离超过 delta_v 才惩罚。"""
        distances = torch.norm(points - center, p=2, dim=1)
        penalty = torch.clamp(distances - self.delta_v, min=0.0) ** 2
        return penalty.mean()

    def _distance_loss(self, centroids, size):
        """叶片中心间距离项：中心太近时惩罚。"""
        if size <= 1:
            return centroids.new_tensor(0.0)

        pairwise = torch.cdist(centroids[:size], centroids[:size], p=2)
        mask = torch.triu(torch.ones(size, size, dtype=torch.bool, device=centroids.device), diagonal=1)
        if not bool(mask.any()):
            return centroids.new_tensor(0.0)
        distances = pairwise[mask]
        penalty = torch.clamp(2.0 * self.delta_d - distances, min=0.0) ** 2
        return penalty.mean()
