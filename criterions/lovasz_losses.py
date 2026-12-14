"""
Lovasz-Softmax 和 Jaccard hinge 损失 PyTorch 实现
论文作者：Maxim Berman 2018 ESAT-PSI KU Leuven (MIT 开源协议)
功能：直接优化 IoU(交并比) 的分割损失，解决传统交叉熵只优化像素分类、忽略分割交并指标的问题
分为二分类 Lovasz-Hinge、多分类 Lovasz-Softmax，附带 IoU 评估、稳定版交叉熵工具
"""
from __future__ import print_function, division

import torch
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np

# 兼容 Python2 / Python3 itertools 接口差异
try:
    from itertools import ifilterfalse
except ImportError:  # Python3
    from itertools import filterfalse


def lovasz_grad(gt_sorted):
    """
    计算 Lovasz 扩展函数相对于排序误差的梯度
    对应论文算法 Alg. 1
    :param gt_sorted: 按误差降序重排后的二值真值掩码 [P]
    :return: jaccard 梯度向量 [P]
    """
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    # 逐位置累积前景像素数量 = 交集
    intersection = gts.float() - gt_sorted.float().cumsum(0)
    # 逐位置累积前景+背景像素数量 = 并集
    union = gts.float() + (1. - gt_sorted.float()).cumsum(0)
    # 逐点计算 Jaccard = 1 - IoU
    jaccard = 1. - intersection / union
    # 差分得到梯度：相邻位置IoU差值
    if p > 1:  # 处理单像素边界case
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def iou_binary(preds, labels, EMPTY=1., ignore=None, per_image=True):
    """
    二分类分割 IoU 计算（前景单类IoU）
    掩码规则：1=前景，0=背景
    :param preds: 预测二值掩码 [B, H, W]
    :param labels: 真值二值掩码 [B, H, W]
    :param EMPTY: 无前景像素时返回的IoU值
    :param ignore: 需要忽略的标签id（空洞/无效像素）
    :param per_image: True=每张图单独算IoU再取均值；False=整batch合并计算
    :return: 平均IoU * 100（百分比）
    """
    if not per_image:
        preds, labels = (preds,), (labels,)
    ious = []
    for pred, label in zip(preds, labels):
        # 交集：真值前景 & 预测前景
        intersection = ((label == 1) & (pred == 1)).sum()
        # 并集：真值前景 | (预测前景且不是忽略像素)
        union = ((label == 1) | ((pred == 1) & (label != ignore))).sum()
        if not union:
            iou = EMPTY
        else:
            iou = float(intersection) / union
        ious.append(iou)
    iou = mean(ious)    # 多张图像IoU取平均
    return 100 * iou


def iou(preds, labels, C, EMPTY=1., ignore=None, per_image=False):
    """
    多分类分割逐类别IoU计算
    :param preds: 预测类别掩码 [B, H, W]
    :param labels: 真值类别掩码 [B, H, W]
    :param C: 总类别数量
    :param EMPTY: 某类无像素时填充的IoU值
    :param ignore: 忽略类id（如255空洞）
    :param per_image: True=单图平均；False=整batch合并统计
    :return: 各类别IoU数组（百分比）
    """
    if not per_image:
        preds, labels = (preds,), (labels,)
    ious = []
    for pred, label in zip(preds, labels):
        iou = []
        for i in range(C):
            # 跳过忽略类别（如Cityscapes空洞标签）
            if i != ignore:
                # 当前类别交集
                intersection = ((label == i) & (pred == i)).sum()
                # 当前类别并集
                union = ((label == i) | ((pred == i) & (label != ignore))).sum()
                if not union:
                    iou.append(EMPTY)
                else:
                    iou.append(float(intersection) / union)
        ious.append(iou)
    # 按类别维度取所有图片均值
    ious = map(mean, zip(*ious))
    return 100 * np.array(ious)


# --------------------------- 二分类损失模块 ---------------------------
def lovasz_hinge(logits, labels, per_image=True, ignore=None):
    """
    二分类 Lovasz-Hinge 损失（输入原始logits，无需sigmoid）
    :param logits: 网络原始输出 [B, H, W]，值域 (-inf, +inf)
    :param labels: 二值真值掩码 [B, H, W]，0=背景，1=前景
    :param per_image: True=单张图分别计算损失再平均；False=整个batch扁平化统一计算
    :param ignore: 需要忽略的像素标签id
    :return: 标量loss
    """
    if per_image:
        # 逐图扁平化计算损失，最后求平均
        loss = mean(lovasz_hinge_flat(*flatten_binary_scores(log.unsqueeze(0), lab.unsqueeze(0), ignore))
                    for log, lab in zip(logits, labels))
    else:
        # 整个batch一次性扁平化计算
        loss = lovasz_hinge_flat(*flatten_binary_scores(logits, labels, ignore))
    return loss


def lovasz_hinge_flat(logits, labels):
    """
    扁平化一维输入的二分类Lovasz-Hinge核心计算
    :param logits: 一维像素logits [P]
    :param labels: 一维二值标签 [P]
    :return: 单批次标量损失
    """
    if len(labels) == 0:
        # 全是忽略像素，梯度置0
        return logits.sum() * 0.
    # 将0/1标签映射为 -1 / +1
    signs = 2. * labels.float() - 1.
    # 计算hinge误差：1 - logit * 符号
    errors = (1. - logits * Variable(signs))
    # 按误差从大到小排序，获取排序索引
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    perm = perm.data
    # 将标签同步按误差顺序重排
    gt_sorted = labels[perm]
    # 计算Lovasz梯度
    grad = lovasz_grad(gt_sorted)
    # ReLU截断误差后与梯度做点积得到最终损失
    loss = torch.dot(F.relu(errors_sorted), Variable(grad))
    return loss


def flatten_binary_scores(scores, labels, ignore=None):
    """
    二分类场景：将BCHW格式展平为一维，过滤掉ignore像素
    :param scores: [B, H, W] logits
    :param labels: [B, H, W] 二值标签
    :param ignore: 忽略像素id
    :return: 过滤后的一维scores, 一维labels
    """
    scores = scores.view(-1)
    labels = labels.view(-1)
    if ignore is None:
        return scores, labels
    # 筛选非忽略像素
    valid = (labels != ignore)
    vscores = scores[valid]
    vlabels = labels[valid]
    return vscores, vlabels


class StableBCELoss(torch.nn.modules.Module):
    """
    数值稳定版二分类交叉熵，避免直接sigmoid+log造成上下溢出
    数学等价于标准BCEWithLogitsLoss
    """
    def __init__(self):
        super(StableBCELoss, self).__init__()

    def forward(self, input, target):
        neg_abs = - input.abs()
        # 稳定数值计算式，防止log(0)溢出
        loss = input.clamp(min=0) - input * target + (1 + neg_abs.exp()).log()
        return loss.mean()


def binary_xloss(logits, labels, ignore=None):
    """
    二分类交叉熵损失封装（输入原始logits）
    :param logits: [B, H, W] 网络输出
    :param labels: [B, H, W] 0/1掩码
    :param ignore: 忽略像素id
    :return: BCE损失均值
    """
    # 扁平化并过滤忽略像素
    logits, labels = flatten_binary_scores(logits, labels, ignore)
    loss = StableBCELoss()(logits, Variable(labels.float()))
    return loss


# --------------------------- 多分类损失模块 ---------------------------
def lovasz_softmax(probas, labels, only_present=False, per_image=False, ignore=None):
    """
    多分类 Lovasz-Softmax 损失（输入softmax后的概率图，值域0~1）
    :param probas: [B, C, H, W] 每通道对应类别概率
    :param labels: [B, H, W] 类别索引真值 0~C-1
    :param only_present: True=仅对图片中存在的类别计算损失，无像素的类别跳过
    :param per_image: True=单图单独算损失再平均
    :param ignore: 忽略标签id
    :return: 标量loss
    """
    if per_image:
        loss = mean(lovasz_softmax_flat(*flatten_probas(prob.unsqueeze(0), lab.unsqueeze(0), ignore), only_present=only_present)
                    for prob, lab in zip(probas, labels))
    else:
        loss = lovasz_softmax_flat(*flatten_probas(probas, labels, ignore), only_present=only_present)
    return loss


def lovasz_softmax_flat(probas, labels, only_present=False):
    """
    扁平化多分类概率图 Lovasz-Softmax 核心计算
    :param probas: [P, C] 展平后像素-类别概率矩阵
    :param labels: [P] 每个像素真值类别索引
    :param only_present: 是否跳过图中不存在的类别
    :return: 所有类别损失均值
    """
    C = probas.size(1)
    losses = []
    for c in range(C):
        # 生成当前类别的二值前景掩码
        fg = (labels == c).float()
        # 若开启only_present且该图无此类像素，则跳过
        if only_present and fg.sum() == 0:
            continue
        # 误差 = |真值前景掩码 - 当前类别预测概率|
        errors = (Variable(fg) - probas[:, c]).abs()
        # 按误差降序排序
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        perm = perm.data
        # 同步重排前景掩码
        fg_sorted = fg[perm]
        # 单类损失 = 误差与Lovasz梯度点积
        losses.append(torch.dot(errors_sorted, Variable(lovasz_grad(fg_sorted))))
    return mean(losses)


def flatten_probas(probas, labels, ignore=None):
    """
    多分类场景：将 [B,C,H,W] 概率图转为 [P,C] 二维矩阵，过滤ignore像素
    :param probas: [B, C, H, W] softmax输出概率
    :param labels: [B, H, W] 真值类别索引
    :param ignore: 忽略像素id
    :return: 过滤后的 (P,C)概率矩阵, (P,)标签向量
    """
    B, C, H, W = probas.size()
    # 维度变换：BCHW -> BHWC -> (B*H*W, C)
    probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)
    labels = labels.view(-1)
    if ignore is None:
        return probas, labels
    # 筛选非忽略像素
    valid = (labels != ignore)
    vprobas = probas[valid.nonzero().squeeze()]
    vlabels = labels[valid]
    return vprobas, vlabels


def xloss(logits, labels, ignore=None):
    """
    多分类交叉熵封装（原生CrossEntropy，输入原始logits无需softmax）
    :param logits: [B, C, H, W] 网络输出
    :param labels: [B, H, W] 真值类别索引
    :param ignore: 忽略像素id（代码固定255）
    :return: CE损失均值
    """
    return F.cross_entropy(logits, Variable(labels), ignore_index=255)


# --------------------------- 工具辅助函数 ---------------------------
def mean(l, ignore_nan=False, empty=0):
    """
    兼容生成器、支持跳过NaN的鲁棒均值计算
    :param l: 可迭代数值序列
    :param ignore_nan: True则过滤np.nan数值
    :param empty: 序列为空时返回值；传'raise'则抛异常
    :return: 均值标量
    """
    l = iter(l)
    if ignore_nan:
        l = ifilterfalse(np.isnan, l)
    try:
        n = 1
        acc = next(l)
    except StopIteration:
        # 迭代器为空
        if empty == 'raise':
            raise ValueError('Empty mean')
        return empty
    # 累加剩余所有数值
    for n, v in enumerate(l, 2):
        acc += v
    if n == 1:
        return acc
    return acc / n