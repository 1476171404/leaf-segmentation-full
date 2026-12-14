"""LSC / CVPPP 风格叶片表型指标与结果表导出。

本模块用于 train.py / report.py 在验证集上计算 **table2（phenotyping）**：
将聚类得到的 **预测实例 id 图** 与 **GT 实例 id 图** 对比，输出 SymBestDice、叶片计数误差等。

输入约定（与 `parts_only_cluster.draw_part_map` 一致）：
  - pred / gt：形状 (H, W) 的 int 图
  - 0 = 背景；1, 2, …, K = 各叶片实例 id（id 数值本身不要求与 GT 对齐，匹配靠 Dice）

主要调用链：
  train val / report.py
    → cluster → pred_instance_map
    → compute_lsc_metrics(pred, gt)
    → summarize_lsc_metrics → write_table2_csv
"""
import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


@dataclass
class LSCImageMetrics:
    """单张验证图的 LSC 指标容器。"""

    filename: str
    SymBestDice: float  # 对称 BestDice，table2 主指标之一（常简称 SBD）
    FgBgDice: float     # 前景 vs 背景二值 Dice（不区分实例 id）
    aDiC: float         # |预测叶片数 - GT 叶片数|
    DiC: float          # 预测叶片数 - GT 叶片数（负值表示少检）
    Pa: float           # 叶片数是否完全一致（0/1）
    PaPM1: float        # 叶片数误差是否 ≤ 1（0/1）


def absDiffCount(inLabel: np.ndarray, gtLabel: np.ndarray) -> float:
    """绝对叶片计数误差 aDiC = |#pred_leaves - #gt_leaves|。"""
    assert inLabel.shape == gtLabel.shape, "Dimensions do not match"
    n_pred_leaves = float(np.sum(np.unique(inLabel) > 0))
    n_gt_leaves = float(np.sum(np.unique(gtLabel) > 0))
    return abs(n_pred_leaves - n_gt_leaves) 


def DiffCount(inLabel: np.ndarray, gtLabel: np.ndarray) -> float:
    """有符号叶片计数误差 DiC = #pred - #gt（少检为负）。"""
    assert inLabel.shape == gtLabel.shape, "Dimensions do not match"
    n_pred_leaves = float(np.sum(np.unique(inLabel) > 0))
    n_gt_leaves = float(np.sum(np.unique(gtLabel) > 0))
    return n_pred_leaves - n_gt_leaves


def PercentageAgree(inLabel: np.ndarray, gtLabel: np.ndarray) -> float:
    """Pa：预测叶片数与 GT 是否完全相等（1.0=相等，0.0=不等）。"""
    assert inLabel.shape == gtLabel.shape, "Dimensions do not match"
    n_pred_leaves = float(np.sum(np.unique(inLabel) > 0))
    n_gt_leaves = float(np.sum(np.unique(gtLabel) > 0))
    return float(n_pred_leaves == n_gt_leaves)


def PercentageAgreePM1(inLabel: np.ndarray, gtLabel: np.ndarray) -> float:
    """Pa±1：叶片数误差是否在 1 片以内（1.0=是，0.0=否）。"""
    assert inLabel.shape == gtLabel.shape, "Dimensions do not match"
    n_pred_leaves = float(np.sum(np.unique(inLabel) > 0))
    n_gt_leaves = float(np.sum(np.unique(gtLabel) > 0))
    diff = np.abs(n_pred_leaves - n_gt_leaves)
    return float(diff <= 1)


def Dice(inLabel: np.ndarray, gtLabel: np.ndarray, i: int, j: int) -> float:
    """两实例 id（pred 中 id=i，gt 中 id=j）之间的标准 Dice 系数。"""
    assert inLabel.shape == gtLabel.shape, "Dimensions do not match"
    inMask = inLabel == i
    gtMask = gtLabel == j
    inSize = float(np.sum(inMask))
    gtSize = float(np.sum(gtMask))
    overlap = float(np.sum(inMask & gtMask))
    denom = inSize + gtSize
    if denom > 1e-8:
        return 2.0 * overlap / denom
    return 0.0


def FGBGDice(inLabel: np.ndarray, gtLabel: np.ndarray) -> float:
    """前景/背景 Dice：把实例 id 压成「是否前景」，不区分哪片叶。"""
    assert inLabel.shape == gtLabel.shape, "Dimensions do not match"
    # 非最小 id 的像素视为前景（通常 0 为背景）
    inFgLabel = (inLabel != np.min(inLabel)).astype(np.uint8)
    gtFgLabel = (gtLabel != np.min(gtLabel)).astype(np.uint8)
    return Dice(inFgLabel, gtFgLabel, 1, 1)


def BestDice(inLabel: np.ndarray, gtLabel: np.ndarray) -> float:
    """单向 BestDice：以 inLabel 中每个预测实例为单位，在 gt 中找 Dice 最大的匹配，再取平均。

    注意：不做匈牙利最优匹配；每个预测 id 独立贪心选 best gt id。
    用于 SymBestDice 的一个方向：BestDice(pred, gt)。
    """
    assert inLabel.shape == gtLabel.shape, "Dimensions do not match"
    in_ids = np.unique(inLabel)
    in_ids = in_ids[in_ids != 0]
    if in_ids.size == 0:
        return 0.0

    gt_ids = np.unique(gtLabel)
    gt_ids = gt_ids[gt_ids != 0]
    if gt_ids.size == 0:
        return 0.0

    score = 0.0
    for i in in_ids:
        sMax = 0.0
        for j in gt_ids:
            s = Dice(inLabel, gtLabel, int(i), int(j))
            if sMax < s:
                sMax = s
        score += sMax
    return score / float(len(in_ids))


def compute_lsc_metrics(
    pred_instance_map: np.ndarray, gt_instance_map: np.ndarray, filename: str = ""
) -> LSCImageMetrics:
    """对单张图汇总全部 LSC 指标（train/report 共用此函数，保证公式一致）。

    Args:
        pred_instance_map: 聚类后的预测实例 id 图 [H, W]
        gt_instance_map:   GT 实例 id 图 [H, W]
        filename:          写入 table2 的文件名（如 plant113_rgb）
    """
    pred = np.asarray(pred_instance_map)
    gt = np.asarray(gt_instance_map)

    # SymBestDice（SBD）：pred→gt 与 gt→pred 两个 BestDice 取 min，对称、惩罚漏检/过检
    sbd = float(np.minimum(BestDice(pred, gt), BestDice(gt, pred)))
    fgbg = float(FGBGDice(pred, gt))
    adic = float(absDiffCount(pred, gt))
    dic = float(DiffCount(pred, gt))
    pa = float(PercentageAgree(pred, gt))
    papm1 = float(PercentageAgreePM1(pred, gt))

    return LSCImageMetrics(
        filename=filename,
        SymBestDice=sbd,
        FgBgDice=fgbg,
        aDiC=adic,
        DiC=dic,
        Pa=pa,
        PaPM1=papm1,
    )


def summarize_lsc_metrics(metrics: Iterable[LSCImageMetrics]) -> Dict[str, Dict[str, float]]:
    """对多张图的 LSC 指标求 mean / std，供 table2 底部 summary 行使用。"""
    ms = list(metrics)
    if len(ms) == 0:
        return {}

    def _mean_std(values: List[float]) -> Tuple[float, float]:
        arr = np.asarray(values, dtype=np.float64)
        return float(arr.mean()), float(arr.std())

    out: Dict[str, Dict[str, float]] = {}
    for key in ["SymBestDice", "FgBgDice", "aDiC", "DiC", "Pa", "PaPM1"]:
        vals = [float(getattr(m, key)) for m in ms]
        mean, std = _mean_std(vals)
        out[key] = {"mean": mean, "std": std}
    return out


def write_table2_csv(path: str, per_image: List[LSCImageMetrics], summary: Dict[str, Dict[str, float]]) -> None:
    """写出 table2_phenotyping.csv：每张图一行 + 末尾 mean/std 汇总。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "SymBestDice", "FgBgDice", "aDiC", "DiC", "Pa", "Pa±1"])
        for m in per_image:
            w.writerow([m.filename, m.SymBestDice, m.FgBgDice, m.aDiC, m.DiC, m.Pa, m.PaPM1])
        w.writerow([])
        w.writerow(["measure", "mean", "std"])
        for k, v in summary.items():
            w.writerow([k, v.get("mean", 0.0), v.get("std", 0.0)])


def coco_stats_to_table(coco_eval: Any) -> Dict[str, float]:
    """将 pycocotools 的 eval.stats 向量转成 {AP, AP50, …} 字典（table1 用）。"""
    stats = getattr(coco_eval, "stats", None)
    if stats is None:
        return {}
    stats = list(stats)
    keys = [
        "AP",
        "AP50",
        "AP75",
        "APs",
        "APm",
        "APl",
        "AR@1",
        "AR@10",
        "AR@100",
        "ARs",
        "ARm",
        "ARl",
    ]
    return {k: float(stats[i]) for i, k in enumerate(keys) if i < len(stats)}


def extract_coco_table(evaluator: Any, iou_type: str = "segm") -> Dict[str, float]:
    """从 train 里 CocoEvaluator 对象提取 COCO 指标（默认 segm → table1_coco_parts.json）。"""
    if evaluator is None:
        return {}
    coco_eval = getattr(evaluator, "coco_eval", {})
    if iou_type not in coco_eval:
        return {}
    return coco_stats_to_table(coco_eval[iou_type])


def write_table1_json(path: str, obj_table: Dict[str, float], part_table: Dict[str, float]) -> None:
    """写出 table1 JSON（单株版通常只有 parts 有值，objects 为空）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"objects": obj_table, "parts": part_table}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_table1_csv(path: str, obj_table: Dict[str, float], part_table: Dict[str, float]) -> None:
    """写出 table1 CSV：objects / parts 两列并排（可选格式）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = sorted(set(obj_table.keys()) | set(part_table.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "objects", "parts"])
        for k in keys:
            w.writerow([k, obj_table.get(k, ""), part_table.get(k, "")])
