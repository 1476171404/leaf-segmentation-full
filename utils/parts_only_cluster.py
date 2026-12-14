"""Parts-only clustering helper.

Why this file exists separately:
- the original utils.myutils.Cluster assumes a fixed channel layout that
  contains both object/global and parts predictions
- in the single-plant rewrite the network output layout changed
- keeping this logic in a separate file avoids editing a large shared utility
  and keeps the new assumptions explicit
"""
from collections import defaultdict

import numpy as np
import torch

from utils.myutils import PrecisionMatrix, bounding_box_from_mask, nms, sigmoid


class PartsOnlyCluster:
    def __init__(
        self,
        mode,
        width,
        height,
        n_classes,
        n_sigma,
        sigma_scale,
        alpha_scale,
        parts_area_thres,
        parts_score_thres,
        apply_offsets=True,
        nms_kernel=1,
        prob_thres=0.5,
    ):
        # 这个类的职责很单一：
        # 输入网络输出张量，输出“每片叶子一个实例”的结果。
        self.mode = mode
        self.width = width
        self.height = height
        self.n_classes = n_classes
        self.n_sigma = n_sigma
        self.sigma_scale = sigma_scale
        self.alpha_scale = alpha_scale
        self.parts_area_thres = parts_area_thres
        self.parts_score_thres = parts_score_thres
        self.apply_offsets = apply_offsets
        self.nms_kernel = nms_kernel
        self.prob_thres = prob_thres

        x_max = int(round(self.width / self.height))
        if self.mode == "np":
            # 预先构造一张坐标网格，后面聚类时直接复用。
            xm = np.linspace(0, x_max, self.width).reshape(1, 1, -1).repeat(self.height, axis=1)
            ym = np.linspace(0, 1, self.height).reshape(1, -1, 1).repeat(self.width, axis=2)
            self.xym = np.concatenate((xm, ym), axis=0)
        elif self.mode == "torch":
            xm = torch.linspace(0, x_max, self.width).view(1, 1, -1).expand(1, self.height, self.width)
            ym = torch.linspace(0, 1, self.height).view(1, -1, 1).expand(1, self.height, self.width)
            self.xym = torch.cat((xm, ym), 0)
            if torch.cuda.is_available():
                self.xym = self.xym.cuda()
        else:
            raise ValueError("Cluster mode must be 'np' or 'torch'")

    def cluster(self, pred):
        # The new prediction tensor starts directly with parts channels.
        #
        # 旧版通道布局里前面还有 object 的通道；
        # 新版这里从第 0 通道开始就是叶片通道。
        height, width = pred.shape[1], pred.shape[2]
        xym = self.xym[:, :height, :width]

        start_parts_spatial_emb = 0
        end_parts_spatial_emb = 2
        start_parts_sigma = end_parts_spatial_emb
        end_parts_sigma = start_parts_sigma + self.n_sigma
        start_parts_seed = end_parts_sigma
        end_parts_seed = start_parts_seed + self.n_classes

        if self.mode == "np":
            # parts_offsets：每个像素向实例中心偏移多少
            parts_offsets = np.tanh(pred[start_parts_spatial_emb:end_parts_spatial_emb])
            # parts_seed：每个像素作为实例中心的置信度
            parts_seed = sigmoid(pred[start_parts_seed:end_parts_seed])
        else:
            parts_offsets = torch.tanh(pred[start_parts_spatial_emb:end_parts_spatial_emb])
            parts_seed = torch.sigmoid(pred[start_parts_seed:end_parts_seed])

        parts_seed_for_mask = parts_seed
        parts_seed_for_center = parts_seed

        if self.apply_offsets:
            # 把原始坐标 + 预测偏移，得到 embedding 空间坐标。
            parts_spatial_emb = xym + parts_offsets
        else:
            parts_spatial_emb = xym

        parts_sigma = pred[start_parts_sigma:end_parts_sigma]

        if isinstance(self.nms_kernel, int) and self.nms_kernel > 1:
            # 对 seed 做 NMS，避免一个实例附近出现太多局部峰值。
            if self.mode == "np":
                parts_seed_for_center = parts_seed.copy()
                for cls_idx in range(self.n_classes):
                    seed = parts_seed_for_center[cls_idx].astype(np.float32)
                    seed_nms = nms(seed[None, None, :, :], kernel=self.nms_kernel)[0, 0]
                    parts_seed_for_center[cls_idx] = seed_nms
                    if float(np.max(parts_seed_for_center[cls_idx])) <= 1e-6:
                        parts_seed_for_center[cls_idx] = parts_seed[cls_idx]
            else:
                parts_seed_for_center = parts_seed.clone()
                for cls_idx in range(self.n_classes):
                    seed = parts_seed_for_center[cls_idx].float().unsqueeze(0).unsqueeze(0)
                    seed_nms = nms(seed, kernel=self.nms_kernel).squeeze(0).squeeze(0)
                    parts_seed_for_center[cls_idx] = seed_nms
                    if float(torch.max(parts_seed_for_center[cls_idx]).item()) <= 1e-6:
                        parts_seed_for_center[cls_idx] = parts_seed[cls_idx]

        # Results keep only leaf instances; there is no enclosing object layer.
        results = {"parts": defaultdict(list)}
        part_count = 0

        for cls_idx in range(self.n_classes):
            # 先挑出属于当前类别的前景候选像素。
            parts_cls_mask = parts_seed_for_mask[cls_idx] > 0.5
            if parts_cls_mask.sum() <= self.parts_area_thres:
                continue

            if self.mode == "np":
                part_xym_masked = xym[np.broadcast_to(parts_cls_mask, xym.shape)].reshape(2, -1)
                parts_spatial_emb_masked = parts_spatial_emb[
                    np.broadcast_to(parts_cls_mask, parts_spatial_emb.shape)
                ].reshape(2, -1)
                parts_sigma_masked = parts_sigma[
                    np.broadcast_to(parts_cls_mask, parts_sigma.shape)
                ].reshape(self.n_sigma, -1)
                parts_seed_masked = parts_seed_for_center[cls_idx][parts_cls_mask]
                parts_unclustered = np.ones(parts_cls_mask.sum(), dtype=np.bool_)
            else:
                part_xym_masked = xym[parts_cls_mask.expand_as(xym)].reshape(2, -1)
                parts_spatial_emb_masked = parts_spatial_emb[
                    parts_cls_mask.expand_as(parts_spatial_emb)
                ].reshape(2, -1)
                parts_sigma_masked = parts_sigma[
                    parts_cls_mask.expand_as(parts_sigma)
                ].reshape(self.n_sigma, -1)
                parts_seed_masked = parts_seed_for_center[cls_idx][parts_cls_mask]
                parts_unclustered = torch.ones(parts_cls_mask.sum()).byte()
                if torch.cuda.is_available():
                    parts_unclustered = parts_unclustered.cuda()

            while parts_unclustered.sum() > self.parts_area_thres:
                # 从当前还没被分配的像素里，找 seed 最高的点作为新实例中心。
                if self.mode == "np":
                    idx = np.where(parts_unclustered, parts_seed_masked, -np.inf).argmax().item()
                else:
                    idx = parts_seed_masked.masked_fill(~parts_unclustered.bool(), float("-inf")).argmax().item()

                part_seed_score = parts_seed_masked[idx]
                if part_seed_score < self.parts_score_thres:
                    # 如果最高 seed 都不够高，就停止聚类。
                    break

                part_center = parts_spatial_emb_masked[:, idx]
                part_sigmas = parts_sigma_masked[:, idx]
                part_prec_mat = PrecisionMatrix(
                    self.mode,
                    part_sigmas,
                    self.sigma_scale,
                    self.alpha_scale,
                    height,
                )

                # 根据当前中心和 sigma，计算所有候选像素属于该实例的概率。
                delta = parts_spatial_emb_masked - part_center.reshape(2, 1)
                if self.mode == "np":
                    prob = np.exp(
                        -0.5
                        * (
                            (delta[0] * part_prec_mat.p_xx * delta[0])
                            + (delta[1] * part_prec_mat.p_yx * delta[0])
                            + (delta[0] * part_prec_mat.p_xy * delta[1])
                            + (delta[1] * part_prec_mat.p_yy * delta[1])
                        )
                    )
                else:
                    prob = torch.exp(
                        -0.5
                        * (
                            (delta[0] * part_prec_mat.p_xx * delta[0])
                            + (delta[1] * part_prec_mat.p_yx * delta[0])
                            + (delta[0] * part_prec_mat.p_yx * delta[1])
                            + (delta[1] * part_prec_mat.p_yy * delta[1])
                        )
                    )

                part_proposal = (prob * parts_unclustered) > self.prob_thres
                parts_unclustered[idx] = False

                if part_proposal.sum() <= self.parts_area_thres:
                    # 太小的实例直接忽略，防止噪声点变成叶子。
                    continue

                parts_unclustered[part_proposal] = False
                part_instance_map = np.zeros((height, width), dtype=np.bool_)

                if self.mode == "np":
                    part_instance_map[parts_cls_mask] = part_proposal
                    part_spatial = parts_spatial_emb_masked[
                        np.broadcast_to(part_proposal, parts_spatial_emb_masked.shape)
                    ].reshape(2, -1)
                    part_xy = part_xym_masked[np.broadcast_to(part_proposal, part_xym_masked.shape)].reshape(2, -1)
                else:
                    if not isinstance(parts_cls_mask, np.ndarray):
                        parts_cls_mask = parts_cls_mask.cpu().numpy().astype(np.bool_)
                    part_instance_map[parts_cls_mask] = part_proposal.cpu().numpy()
                    part_spatial = parts_spatial_emb_masked[
                        part_proposal.expand_as(parts_spatial_emb_masked)
                    ].reshape(2, -1).cpu().numpy()
                    part_xy = part_xym_masked[
                        part_proposal.expand_as(part_xym_masked)
                    ].reshape(2, -1).cpu().numpy()

                part_count += 1
                # 把这一片叶子的所有信息保存下来，供评估和可视化使用。
                results["parts"][str(cls_idx)].append(
                    {
                        "part_mask": part_instance_map,
                        "part_embeddings": part_spatial,
                        "part_coordinates": part_xy,
                        "part_score": float(part_seed_score),
                        "part_center": part_center,
                        "part_sigma": part_prec_mat,
                        "part_id": part_count,
                    }
                )

        return results

    def convert_results_to_coco(self, results):
        # Export only leaf instances for COCO-style evaluation.
        part_boxes = []
        part_scores = []
        part_labels = []
        part_masks = []

        for cls_id in results["parts"].keys():
            for part in results["parts"][cls_id]:
                part_mask = part["part_mask"].astype(np.uint8)
                x_tl, y_tl, w, h = bounding_box_from_mask(part_mask)
                part_boxes.append([x_tl, y_tl, w, h])
                part_scores.append(float(part["part_score"]))
                part_labels.append(int(cls_id) + 1)
                part_masks.append(part_mask)

        return {
            "boxes": part_boxes,
            "scores": part_scores,
            "labels": part_labels,
            "masks": part_masks,
        }

    def draw_part_map(self, results, cls_idx):
        # Render a dense instance-id map for LSC/leaf-count style metrics.
        part_map = np.zeros((self.height, self.width), dtype=np.uint8)
        for idx, part in enumerate(results["parts"][cls_idx], start=1):
            part_mask = part["part_mask"].astype(np.uint8)
            part_map[part_mask > 0] = idx
        return part_map
