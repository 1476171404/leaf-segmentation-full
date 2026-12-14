"""
 执行自动化后处理步骤：基于网络预测对作物叶片与植株实例进行聚类。
 """
import collections
import math
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import skimage.io
import torch
import torch.nn as nn
from matplotlib import patches
from PIL import Image
from torch.utils.tensorboard import SummaryWriter


def bounding_box_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
  """根据二值 mask 计算外接矩形框。

  Args:
      mask (np.ndarray): 二值 mask，形状为 (h, w)

  Returns:
      Tuple[int, int, int, int]: 左上角 x、左上角 y、宽度、高度
  """
  mask = mask.squeeze()
  mask_height, mask_width = mask.shape
  
  s = np.where(mask > 0)
  
  py = s[0]
  px = s[1]
  
  y_top_left = np.min(py)
  x_top_left = np.min(px)
  assert y_top_left >= 0,'y_top_left of bounding box must be >= 0 but is {:d} px'.format(y_top_left)
  assert x_top_left >= 0,'x_top_left of bounding box must be >= 0 but is {:d} px'.format(x_top_left)
  
  y_bottom_right = np.max(py)
  x_bottom_right = np.max(px)
  assert y_bottom_right < mask_height, 'y_bottom_right of bounding box must be < {:d} px but is {:d} px'.format(mask_height, y_bottom_right)
  assert x_bottom_right < mask_width, 'x_bottom_right of bounding box must be < {:d} px but is {:d} px'.format(mask_width, x_bottom_right)
  
  box_width = x_bottom_right - x_top_left + 1
  box_height = y_bottom_right - y_top_left + 1
  assert box_width > 0, 'Width of bounding box must be > 0 but is {:d} px'.format(box_width)
  assert box_height > 0, 'Height of bounding box must be > 0 but is {:d} px'.format(box_height)

  return x_top_left, y_top_left, box_width, box_height

def get_contours(mask: np.ndarray) -> List:
  """根据二值 mask 计算轮廓。

  Args:
      mask (np.ndarray): 二值 mask，形状为 (h, w)

  Returns:
      List: 轮廓列表（详见 OpenCV 文档）
  """
  mask = mask.squeeze().astype(np.uint8)
  if cv2.__version__ == '3.4.2':
    _, cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_NONE)
  else:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

  return cnts

class Prediction():
  """单张图像对应的预测结果容器（主要保存预测/元信息文件的路径）。"""
  def __init__(self, path: str, pred: str, channels: int, width: int, height: int, dtype: str):
    self.path = path

    # 网络预测文件名
    self.pred = pred

    # 预测张量形状：C x H x W
    self.channels = channels
    self.width = width
    self.height = height

    dtype_converter = {"float32" : np.float32, "float64" : np.float64}
    self.dtype = dtype_converter[dtype]

  def load(self) -> np.ndarray:
    """从磁盘读取网络预测。

    Returns:
        np.ndarray: 网络预测（C, H, W）
    """
    path_to_pred = os.path.join(self.path, self.pred)
    pred = np.fromfile(path_to_pred, dtype=self.dtype)
    pred = np.reshape(pred, (self.channels, self.height, self.width))

    return pred

  @staticmethod
  def is_pred(filename: str) -> bool:
    """判断给定文件是否为预测文件。"""
    extensions = ['.pred']

    return any([filename.endswith(ext) for ext in extensions])

  @staticmethod
  def is_meta(filename: str) -> bool:
    """判断给定文件是否为元信息（meta）文件。"""
    extensions = ['.meta']

    return any([filename.endswith(ext) for ext in extensions])

def get_all_predictions(path: str) -> List[Prediction]:
  """读取磁盘上保存的所有预测结果。

  该函数主要供 `report.py` 使用。

  Args:
      path (str): 保存预测结果的目录路径

      目录需要满足如下结构：
      ├── train
      │   ├── 0002
      │   │   ├── 0056.meta
      │   │   ├── 0056.pred
      │   ├── 0004
      │   │   ├── 0056.meta
      │   │   ├── 0056.pred

  Returns:
      List[Prediction]: 预测结果列表
  """
  if not os.path.isdir(path):
    return []

  predictions = []

  directories = [directory for directory in os.listdir(path) if os.path.isdir(os.path.join(path, directory))]
  directories.sort(reverse=True)

  for directory in directories:
    path_to_pred_dir = os.path.join(path, directory)
    network_preds = [filename for filename in os.listdir(path_to_pred_dir) if Prediction.is_pred(filename)]

    for network_pred in network_preds:
      filename = network_pred.split(".")[0]
      meta_data = filename + ".meta"
      with open(os.path.join(path_to_pred_dir, meta_data), "r") as istream:
        lines = istream.readlines()
        channels = int(lines[0].strip())
        height = int(lines[1].strip())
        width = int(lines[2].strip())
        dtype = str(lines[3].strip()) 

      predictions.append(Prediction(path_to_pred_dir, network_pred, channels, width, height, dtype))

  return predictions

def sigmoid(x: np.ndarray) -> np.ndarray:
  """计算 sigmoid 激活函数。

  注意：该函数用于 numpy 数组。

  Args:
      x (np.ndarray): 输入数组

  Returns:
      np.ndarray: 输出数组
  """
  return 1 / (1 + np.exp(-x))

class PrecisionMatrix():
  """精度矩阵（precision matrix）参数容器，并用于计算概率边界/范围。"""
  def __init__(self, mode: str, values: Union[np.ndarray, torch.Tensor], sigma_scale: float, alpha_scale: float, height: float):
    self.mode = mode # {'np', 'torch'}
    self.alpha_scale = alpha_scale
    self.sigma_scale = sigma_scale
    self.height = height
    self.alpha = 0 # 旋转角

    if self.mode == 'np':
      l_11 = np.exp(values[0] * self.sigma_scale)
  
      try:
        l_22 = np.exp(values[1] * self.sigma_scale)
      except IndexError:
        l_22 = l_11
  
      try:
        self.alpha = (values[2] * self.alpha_scale) * (math.pi / 2)
      except IndexError:
        self.alpha = np.zeros_like(l_11)
  
      self.p_xx = np.power(np.cos(self.alpha), 2) *  l_11 + np.power(np.sin(self.alpha), 2) * l_22
      self.p_yy = np.power(np.sin(self.alpha), 2) *  l_11 + np.power(np.cos(self.alpha), 2) * l_22
      self.p_yx = -np.cos(self.alpha) * np.sin(self.alpha) * l_11 + np.sin(self.alpha)*np.cos(self.alpha) * l_22
      self.p_xy = self.p_yx
        
      # 精度矩阵
      self.precision_mat = np.array([[self.p_xx, self.p_xy], [self.p_yx, self.p_yy]])
  
      # 正定性检查
      eigvals, _ = np.linalg.eig(self.precision_mat)
      assert np.all((eigvals + 1e-8) >= 0)

    elif self.mode == 'torch':
      l_11 = torch.exp(values[0] * self.sigma_scale)

      try:
        l_22 = torch.exp(values[1] * self.sigma_scale)
      except IndexError:
        l_22 = l_11

      try:
        self.alpha = torch.tanh(values[2] * self.alpha_scale) * (math.pi / 2)
      except IndexError:
        self.alpha = torch.zeros_like(l_11)

      _p_xx = torch.pow(l_11, 2)
      _p_yy = torch.pow(l_22, 2)

      self.p_xx = torch.pow(torch.cos(self.alpha), 2) * _p_xx + torch.pow(torch.sin(self.alpha), 2) * _p_yy
      self.p_yy = torch.pow(torch.sin(self.alpha), 2) * _p_xx + torch.pow(torch.cos(self.alpha), 2) * _p_yy
      self.p_yx = -torch.cos(self.alpha)*torch.sin(self.alpha)*_p_xx + torch.sin(self.alpha)*torch.cos(self.alpha)* _p_yy
      self.p_xy = self.p_yx

      # 精度矩阵
      if values.is_cuda:
        self.precision_mat = torch.cuda.FloatTensor([[self.p_xx, self.p_yx], [self.p_yx, self.p_yy]])
      else:
        self.precision_mat = torch.Tensor([[self.p_xx, self.p_xy], [self.p_yx, self.p_yy]])

      # 正定性检查
      eigvals = torch.eig(self.precision_mat)
      assert all(eigvals.eigenvalues[:,0] >= 0)

  def gaussian(self, dx: float, dy: float) -> float:
    """计算二维高斯函数值。

    Args:
        dx (float): 相对均值在 x 方向的偏移
        dy (float): 相对均值在 y 方向的偏移

    Returns:
        float: 二维高斯函数值
    """
    if self.mode == 'np':
      value = np.exp(-(1/2)* ((dx * self.p_xx * dx) + (dy * self.p_yx * dx) +  (dx * self.p_yx * dy) + (dy * self.p_yy * dy)))
    elif self.mode == 'torch':
      value = torch.exp(-(1/2)* ((dx * self.p_xx * dx) + (dy * self.p_yx * dx) +  (dx * self.p_yx * dy) + (dy * self.p_yy * dy)))
    
    return value

  def gaussian_margin(self, x: np.ndarray, p: float=0.5) -> float:
    """在给定概率阈值 p 下，计算向量 x 方向上的边界尺度。

    Args:
        x (np.ndarray): 形状为 (2,) 的向量
        p (float, optional): 概率边界阈值，默认 0.5

    Returns:
        float: 将向量 x 缩放到达到概率 p 所需的尺度系数
    """
    if self.mode == 'np':
      margin = np.sqrt(- (2*np.log(p)) / (x[0]**2*self.p_xx + x[1]*self.p_yx*x[0] + x[0]*self.p_yx*x[1] + x[1]**2*self.p_yy))
    elif self.mode == 'torch':
      margin = torch.sqrt(- (2*torch.log(p)) / (x[0]**2*self.p_xx + x[1]*self.p_yx*x[0] + x[0]*self.p_yx*x[1] + x[1]**2*self.p_yy))

    x_margin = x[0] * margin
    y_margin = x[1] * margin
    check_margin = self.gaussian(x_margin, y_margin)
    if self.mode == 'np':
      assert np.abs(check_margin - p) < 1e-2
    elif self.mode == 'torch':
      assert torch.abs(check_margin - p) < 1e-2

    return margin

  def get_ellipse_params(self) -> Tuple[int, int, float, np.ndarray, np.ndarray]:
    """计算该精度矩阵对应的椭圆参数。

    Returns:
        Tuple[int, int, float, np.ndarray, np.ndarray]: 椭圆的高、宽、角度，以及两条特征方向向量
    """
    if not isinstance(self.precision_mat, np.ndarray):
      self.precision_mat = self.precision_mat.cpu().numpy()

    eigvals, eigvecs = np.linalg.eig(self.precision_mat)
    assert np.all(eigvals >= 0)

    # 计算长轴与短轴
    width = int(np.ceil(self.gaussian_margin(eigvecs[:,0]) * self.height))
    height = int(np.ceil(self.gaussian_margin(eigvecs[:,1]) * self.height))
    angle = np.arctan2(eigvecs[1,0], eigvecs[0,0])
    angle = np.arctan2(np.sin(self.alpha), np.cos(self.alpha))

    v1 = eigvecs[:,0] * width
    v2 = eigvecs[:,1] * height

    # 修正：用于更准确地计算宽和高
    r = np.array([[np.cos(self.alpha), -np.sin(self.alpha)], [np.sin(self.alpha), np.cos(self.alpha)]])
    save_pxx = self.p_xx
    save_pyy = self.p_yy
    save_pyx = self.p_yx
    save_pxy = self.p_xy 
    pmat = r @ self.precision_mat @ r.T # 坐标基变换
    self.p_xx = pmat[0,0]
    self.p_yy = pmat[1,1]
    self.p_yx = pmat[1,0]
    self.p_xy = pmat[0,1]
    width = int(np.ceil(self.gaussian_margin(np.array([1, 0])) * self.height)) # x 轴尺度
    height = int(np.ceil(self.gaussian_margin(np.array([0, 1])) * self.height)) # y 轴尺度
    self.p_xx = save_pxx
    self.p_yy = save_pyy
    self.p_yx = save_pyx
    self.p_xy = save_pxy

    return (height, width , angle, v1, v2)

class Cluster():
  """后处理：基于空间嵌入（spatial embeddings）对 parts 与 objects 进行聚类。"""
  def __init__(self,
               mode: str,
               width: int,
               height: int,
               n_classes:int,
               n_sigma: int,
               sigma_scale:float,
               alpha_scale: float,
               parts_area_thres: int,
               parts_score_thres: float,
               objects_area_thres: int,
               objects_score_thres: float,
               apply_offsets: bool = True,
               nms_kernel: int = 1,
               prob_thres: float = 0.5):
    self.mode = mode # {'np', 'torch'}
    self.width = width
    self.height = height
    self.n_classes = n_classes
    self.n_sigma = n_sigma
    self.sigma_scale = sigma_scale
    self.alpha_scale = alpha_scale
    self.parts_area_thres = parts_area_thres
    self.parts_score_thres = parts_score_thres
    self.objects_area_thres = objects_area_thres
    self.objects_score_thres = objects_score_thres
    self.apply_offsets = apply_offsets
    self.nms_kernel = nms_kernel
    self.prob_thres = prob_thres

    # 构建坐标图
    x_max = int(round(self.width / self.height))
    if self.mode == 'np':
      xm = np.linspace(0, x_max, self.width).reshape(1, 1, -1).repeat(self.height, axis=1)
      ym = np.linspace(0, 1, self.height).reshape(1, -1, 1).repeat(self.width, axis=2)
      self.xym = np.concatenate((xm, ym), axis=0) # (2 x h x w)
    elif self.mode == 'torch':
      xm = torch.linspace(0, x_max, self.width).view(1, 1, -1).expand(1, self.height, self.width)
      ym = torch.linspace(0, 1, self.height).view(1, -1, 1).expand(1, self.height, self.width)
      self.xym = torch.cat((xm, ym), 0) # (2 x h x w)

      if torch.cuda.is_available():
        self.xym = self.xym.cuda()
    else:
      assert False, 'Cluster mode is not valid - set it either to "np" or "torch".'

  def cluster(self, pred: Union[np.ndarray, torch.Tensor]) -> Dict:
    """根据网络预测执行聚类。

    Args:
        pred (Union[np.ndarray, torch.Tensor]): 网络预测（channels, h, w）

        注意：该类的 mode 需要与 pred 的类型匹配（'np' 或 'torch'）。

    Returns:
        Dict: 聚类结果
    """
    height, width = pred.shape[1], pred.shape[2]
    xym = self.xym[:, :height, :width]

    # 计算各通道在网络输出中的索引范围
    start_objects_spatial_emb = 0
    end_objects_spatial_emb = 2

    start_objects_sigma = end_objects_spatial_emb
    end_objects_sigma = start_objects_sigma + self.n_sigma

    start_parts_spatial_emb = end_objects_sigma
    end_parts_spatial_emb = start_parts_spatial_emb + 2

    start_parts_sigma = end_parts_spatial_emb
    end_parts_sigma = start_parts_sigma + self.n_sigma

    start_objects_seed = end_parts_sigma
    end_objects_seed = start_objects_seed + self.n_classes

    start_parts_seed = end_objects_seed
    end_parts_seed = start_parts_seed + self.n_classes

    # 从网络输出中提取各分支预测
    if self.mode == 'np':
      parts_offsets = np.tanh(pred[start_parts_spatial_emb: end_parts_spatial_emb]) # (2, h, w)
      objects_offsets = np.tanh(pred[start_objects_spatial_emb: end_objects_spatial_emb]) # (2, h, w)

      parts_seed = sigmoid(pred[start_parts_seed: end_parts_seed]) # (n_classes, h, w)
      objects_seed = sigmoid(pred[start_objects_seed: end_objects_seed]) # (n_classes, h, w)
    elif self.mode == 'torch':
      parts_offsets = torch.tanh(pred[start_parts_spatial_emb: end_parts_spatial_emb]) # (2, h, w)
      objects_offsets = torch.tanh(pred[start_objects_spatial_emb: end_objects_spatial_emb]) # (2, h, w)

      parts_seed = torch.sigmoid(pred[start_parts_seed: end_parts_seed]) # (n_classes, h, w)
      objects_seed = torch.sigmoid(pred[start_objects_seed: end_objects_seed]) # (n_classes, h, w)

    parts_seed_for_mask = parts_seed  # 前景 mask 用原始 seed，避免 NMS 把整片前景压成少量点导致无实例
    objects_seed_for_mask = objects_seed  # 同上：object 前景 mask 不使用 NMS 后 seed
    parts_seed_for_center = parts_seed  # 选中心点默认用原始 seed（若启用 NMS 会在下面替换）
    objects_seed_for_center = objects_seed  # 同上

    if self.apply_offsets:
      parts_spatial_emb = xym + parts_offsets # (2, h, w)
      objects_spatial_emb = xym + parts_offsets + objects_offsets # (2, h, w)
    else:
      parts_spatial_emb = xym
      objects_spatial_emb = xym

    parts_sigma = pred[start_parts_sigma:end_parts_sigma] # (n_sigma, h, w)
    objects_sigma = pred[start_objects_sigma: end_objects_sigma] # (n_sigma, h, w)

    # 对 seed 图做 NMS（减少同一叶片内部多个中心导致的过分裂）
    if isinstance(self.nms_kernel, int) and self.nms_kernel > 1:
      if self.mode == 'np':
        parts_seed_for_center = parts_seed.copy()  # 仅对“选中心点”的 seed 做 NMS，不影响前景 mask
        objects_seed_for_center = objects_seed.copy()  # 同上
        for _cls_idx in range(self.n_classes):
          _seed = parts_seed_for_center[_cls_idx].astype(np.float32)  # 取出单类 seed（用于中心点 NMS）
          _seed_nms = nms(_seed[None, None, :, :], kernel=self.nms_kernel)[0, 0]  # NMS 抑制邻域内非极大值
          parts_seed_for_center[_cls_idx] = _seed_nms  # 用 NMS 后 seed 选中心点
          if float(np.max(parts_seed_for_center[_cls_idx])) <= 1e-6:  # 若 NMS 抑制过强导致几乎全为 0，则回退
            parts_seed_for_center[_cls_idx] = parts_seed[_cls_idx]  # 回退到原始 seed，避免完全选不出中心点

          _oseed = objects_seed_for_center[_cls_idx].astype(np.float32)  # object 分支同理
          _oseed_nms = nms(_oseed[None, None, :, :], kernel=self.nms_kernel)[0, 0]  # object seed 的 NMS
          objects_seed_for_center[_cls_idx] = _oseed_nms  # 用 NMS 后 object seed 选中心点
          if float(np.max(objects_seed_for_center[_cls_idx])) <= 1e-6:  # 若 NMS 抑制过强导致几乎全为 0，则回退
            objects_seed_for_center[_cls_idx] = objects_seed[_cls_idx]  # 回退到原始 seed，避免完全选不出中心点
      elif self.mode == 'torch':
        parts_seed_for_center = parts_seed.clone()  # torch 模式：仅复制用于中心点选择的 seed
        objects_seed_for_center = objects_seed.clone()  # 同上
        for _cls_idx in range(self.n_classes):
          _seed = parts_seed_for_center[_cls_idx].float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
          _seed_nms = nms(_seed, kernel=self.nms_kernel).squeeze(0).squeeze(0)  # NMS 后还原到 (H,W)
          parts_seed_for_center[_cls_idx] = _seed_nms  # 用 NMS seed 选中心点
          if float(torch.max(parts_seed_for_center[_cls_idx]).item()) <= 1e-6:  # 若 NMS 抑制过强导致几乎全为 0，则回退
            parts_seed_for_center[_cls_idx] = parts_seed[_cls_idx]  # 回退到原始 seed，避免完全选不出中心点

          _oseed = objects_seed_for_center[_cls_idx].float().unsqueeze(0).unsqueeze(0)  # object seed (1,1,H,W)
          _oseed_nms = nms(_oseed, kernel=self.nms_kernel).squeeze(0).squeeze(0)  # object seed NMS
          objects_seed_for_center[_cls_idx] = _oseed_nms  # 用 NMS 后 object seed 选中心点
          if float(torch.max(objects_seed_for_center[_cls_idx]).item()) <= 1e-6:  # 若 NMS 抑制过强导致几乎全为 0，则回退
            objects_seed_for_center[_cls_idx] = objects_seed[_cls_idx]  # 回退到原始 seed，避免完全选不出中心点

    # --- 聚类 ---
    results = {}
    results["parts"] = defaultdict(list)
    results["objects"] = defaultdict(list)

    object_count = 0
    part_count = 0

    # 开始对 parts（叶片）进行聚类
    for cls_idx in range(self.n_classes):
      # 获取所有前景像素
      parts_cls_mask = parts_seed_for_mask[cls_idx] > 0.5 # (h, w)  # 注意：这里用原始 seed 做前景，避免 NMS 造成前景过稀

      if parts_cls_mask.sum() > self.parts_area_thres:
        if self.mode == 'np':
          # 获取前景像素在坐标图中的坐标
          part_xym_masked = xym[np.broadcast_to(parts_cls_mask, xym.shape)].reshape(2, -1) # (2, n)

          # 获取前景像素对应的预测值
          parts_spatial_emb_masked = parts_spatial_emb[np.broadcast_to(parts_cls_mask, parts_spatial_emb.shape)].reshape(2, -1) # (2, n)
          objects_spatial_emb_masked = objects_spatial_emb[np.broadcast_to(parts_cls_mask, objects_spatial_emb.shape)].reshape(2, -1) # (2, n)
          parts_sigma_masked = parts_sigma[np.broadcast_to(parts_cls_mask, parts_sigma.shape)].reshape(self.n_sigma, -1) # (n_sigma, n)
          parts_seed_masked = parts_seed_for_center[cls_idx][parts_cls_mask] # (n, )  # 注意：这里用 NMS 后 seed 选中心点

          # 将所有前景像素初始化为“未聚类”
          parts_unclustered = np.ones(parts_cls_mask.sum(), dtype=np.bool_) # (n, )
        elif self.mode == 'torch':
          part_xym_masked = xym[parts_cls_mask.expand_as(xym)].reshape(2, -1) # (2, n)

          parts_spatial_emb_masked = parts_spatial_emb[parts_cls_mask.expand_as(parts_spatial_emb)].reshape(2, -1) # (2, n)
          objects_spatial_emb_masked = objects_spatial_emb[parts_cls_mask.expand_as(objects_spatial_emb)].reshape(2, -1) # (2, n)
          parts_sigma_masked = parts_sigma[parts_cls_mask.expand_as(parts_sigma)].reshape(self.n_sigma, -1) # (n_sigma, n)
          parts_seed_masked = parts_seed_for_center[cls_idx][parts_cls_mask] # (n, )  # torch 分支同理：中心点用 NMS seed

          # 将所有前景像素初始化为“未聚类”
          parts_unclustered = torch.ones(parts_cls_mask.sum()).byte() # (n, )
          if torch.cuda.is_available():
            parts_unclustered = parts_unclustered.cuda()

        # 逐个实例进行聚类
        while(parts_unclustered.sum()) > self.parts_area_thres:
          if self.mode == 'np':
            # 在未聚类像素中选择 seed 分数最高的像素作为中心
            idx = (parts_seed_masked * parts_unclustered.astype(np.float32)).argmax().item()
          elif self.mode == 'torch':
            idx = (parts_seed_masked * parts_unclustered.float()).argmax().item()

          part_seed_score = parts_seed_masked[idx]
          if part_seed_score < self.parts_score_thres:
            break
          
          part_center = parts_spatial_emb_masked[: , idx] # (2, )
          part_sigmas = parts_sigma_masked[:, idx] # (n_sigma)
          part_prec_mat = PrecisionMatrix(self.mode, part_sigmas, self.sigma_scale, self.alpha_scale, height)

          # 计算中心到所有前景像素的高斯概率（可视作“距离”）
          delta = (parts_spatial_emb_masked - part_center.reshape(2, 1)) # (2, n)
          if self.mode == 'np':
            prob = np.exp(-(1/2) * (
                                    (delta[0] * part_prec_mat.p_xx * delta[0]) + \
                                    (delta[1] * part_prec_mat.p_yx * delta[0]) + \
                                    (delta[0] * part_prec_mat.p_xy * delta[1]) + \
                                    (delta[1] * part_prec_mat.p_yy * delta[1])
                                   )
                         ) # (n, )
          elif self.mode == 'torch':
            prob = torch.exp(-(1/2) * ((delta[0] * part_prec_mat.p_xx * delta[0]) + \
                                       (delta[1] * part_prec_mat.p_yx * delta[0]) + \
                                       (delta[0] * part_prec_mat.p_yx * delta[1]) + \
                                       (delta[1] * part_prec_mat.p_yy * delta[1])
                                      )) # (n, )
                
          part_proposal = ((prob * parts_unclustered) > self.prob_thres)
          parts_unclustered[idx] = False # 将中心点标记为已聚类，避免死循环
  
          if part_proposal.sum() > self.parts_area_thres:
            parts_unclustered[part_proposal] = False
            # 当前实例的二值 mask
            part_instance_map = np.zeros((height, width), dtype=np.bool_)
            if self.mode == 'np':
              part_instance_map[parts_cls_mask] = part_proposal

              # 当前实例的空间嵌入
              part_spatial_emb = parts_spatial_emb_masked[np.broadcast_to(part_proposal, parts_spatial_emb_masked.shape)].reshape(2, -1)

              # 当前实例在 object 空间中的嵌入（用于 parts->objects 的归属）
              object_spatial_emb = objects_spatial_emb_masked[np.broadcast_to(part_proposal, objects_spatial_emb_masked.shape)].reshape(2, -1)

              # 当前实例在原图坐标系中的坐标
              part_xym = part_xym_masked[np.broadcast_to(part_proposal, part_xym_masked.shape)].reshape(2, -1)
            elif self.mode == 'torch':
              if not isinstance(parts_cls_mask, np.ndarray):
                parts_cls_mask = parts_cls_mask.cpu().numpy().astype(np.bool_)
              part_instance_map[parts_cls_mask] = part_proposal.cpu().numpy()

              # 当前实例的空间嵌入
              part_spatial_emb = parts_spatial_emb_masked[part_proposal.expand_as(parts_spatial_emb_masked)].reshape(2, -1).cpu().numpy()

              # 当前实例在 object 空间中的嵌入
              object_spatial_emb = objects_spatial_emb_masked[part_proposal.expand_as(objects_spatial_emb_masked)].reshape(2, -1).cpu().numpy()

              # 当前实例在原图坐标系中的坐标
              part_xym = part_xym_masked[part_proposal.expand_as(part_xym_masked)].reshape(2, -1).cpu().numpy()

            part_count += 1
            part = {"part_mask": part_instance_map,
                    "part_embeddings": part_spatial_emb,
                    "object_embeddings": object_spatial_emb,
                    "part_coordinates": part_xym,
                    "part_score": part_seed_score,
                    "part_center": part_center,
                    "part_sigma": part_prec_mat,
                    "part_id": part_count,
                    "belongs_to_object": False}

            results["parts"][str(cls_idx)].append(part)
            
      # --- 当前类别的 parts 聚类完成，下面将 parts 合并/归属到 objects ---
      # 获取 object 前景像素
      objects_cls_mask = objects_seed_for_mask[cls_idx] > 0.5 # (h, w)  # object 前景也用原始 seed，避免 NMS 抑制后无 object
      if objects_cls_mask.sum() > self.objects_area_thres:
        if self.mode == 'np':
          # 获取 object 前景像素坐标
          objects_xym_masked = xym[np.broadcast_to(objects_cls_mask, xym.shape)].reshape(2, -1) # (2, n)
          
          # 获取 object 前景像素对应预测
          objects_spatial_emb_masked = objects_spatial_emb[np.broadcast_to(objects_cls_mask, objects_spatial_emb.shape)].reshape(2, -1) # (2, n)
          objects_sigma_masked = objects_sigma[np.broadcast_to(objects_cls_mask, objects_sigma.shape)].reshape(self.n_sigma, -1) # (n_sigma, n)
          objects_seed_masked = objects_seed_for_center[cls_idx][objects_cls_mask] # (n, )  # object 中心点用 NMS seed

          # 将 object 前景像素初始化为“未聚类”
          objects_unclustered = np.ones(objects_cls_mask.sum(), dtype=np.bool_) # (n, )
        elif self.mode == 'torch':
          objects_xym_masked = xym[objects_cls_mask.expand_as(xym)].reshape(2, -1) # (2, n)

          objects_spatial_emb_masked = objects_spatial_emb[objects_cls_mask.expand_as(objects_spatial_emb)].reshape(2, -1) # (2, n)
          objects_sigma_masked = objects_sigma[objects_cls_mask.expand_as(objects_sigma)].reshape(self.n_sigma, -1) # (n_sigma, n)
          objects_seed_masked = objects_seed_for_center[cls_idx][objects_cls_mask] # (n, )  # torch 分支同理：object 中心点用 NMS seed

          # 将 object 前景像素初始化为“未聚类”
          objects_unclustered = torch.ones(objects_cls_mask.sum()).byte() # (n, )
          if torch.cuda.is_available():
            objects_unclustered = objects_unclustered.cuda()

        while(objects_unclustered.sum()) > self.objects_area_thres:
          if self.mode == 'np':
            idx = (objects_seed_masked * objects_unclustered.astype(np.float32)).argmax().item()
          elif self.mode == 'torch':
            idx = (objects_seed_masked * objects_unclustered.float()).argmax().item()

          objects_seed_score = objects_seed_masked[idx]
          if objects_seed_score < self.objects_score_thres:
            break

          object_center = objects_spatial_emb_masked[:, idx]  # (2, )
          object_sigmas = objects_sigma_masked[:, idx] # (n_sigma)
          object_prec_mat = PrecisionMatrix(self.mode, object_sigmas, self.sigma_scale, self.alpha_scale, height)
          objects_unclustered[idx] = False

          object_has_parts = False
          object_area = 0.0

          # 将同类别的每个 part 归属到某个 object
          object_part_idx = []
          for idx, part in enumerate(results["parts"][str(cls_idx)]):
            if part["belongs_to_object"]:
              # 避免重复归属
              continue

            # 计算高斯概率
            if self.mode == 'np':
              delta = part["object_embeddings"] - object_center.reshape(2, 1)
              prob = np.exp(-(1/2) * ((delta[0] * object_prec_mat.p_xx * delta[0]) + \
                                      (delta[1] * object_prec_mat.p_yx * delta[0]) + \
                                      (delta[0] * object_prec_mat.p_yx * delta[1]) + \
                                      (delta[1] * object_prec_mat.p_yy * delta[1])
                                     )) # (n, )
              # 检查：part 的 embedding 是否有至少 50% 落在该 object 的高斯范围内
              ratio = (np.sum(prob > self.prob_thres)) / (prob.shape[0])
            elif self.mode == 'torch':
              part_object_embeddings = torch.from_numpy(part["object_embeddings"])
              if torch.cuda.is_available():
                part_object_embeddings = part_object_embeddings.cuda()

              delta = part_object_embeddings - object_center.reshape(2, 1)
              prob = torch.exp(-(1/2) * ((delta[0] * object_prec_mat.p_xx * delta[0]) + \
                                         (delta[1] * object_prec_mat.p_yx * delta[0]) + \
                                         (delta[0] * object_prec_mat.p_yx * delta[1]) + \
                                         (delta[1] * object_prec_mat.p_yy * delta[1])
                                        )) # (n, )
              # 检查：part 的 embedding 是否有至少 50% 落在该 object 的高斯范围内
              ratio = (torch.sum(prob > self.prob_thres)).float() / float((prob.shape[0]))

            if ratio < 0.5:
              # 该 part 落入该 object 的比例不足
              continue

            object_has_parts = True
            object_area += part["part_mask"].sum()
            object_part_idx.append(idx)
            part["belongs_to_object"] = True

            # 将该 part 对应的像素在 object 前景集合中标记为已聚类
            for j in range(part["part_coordinates"].shape[1]):
              part_coord = part["part_coordinates"][:, j].reshape(2, 1)
              if self.mode == 'np':
                # 检查该坐标是否在 object 前景掩码中
                part_coord_in_fg_mask = np.all(objects_xym_masked == part_coord, axis=0)
                if np.any(part_coord_in_fg_mask):
                  objects_unclustered[part_coord_in_fg_mask.argmax()] = False
              elif self.mode == 'torch':
                part_coord = torch.Tensor(part_coord)
                part_coord = part_coord.to(objects_xym_masked.device)
                part_coord_in_fg_mask = (objects_xym_masked == part_coord).all(dim=0)
                if part_coord_in_fg_mask.any():
                  objects_unclustered[part_coord_in_fg_mask.argmax()] = False
                
          if object_has_parts:
            if object_area > self.objects_area_thres:
              object_count += 1
              if self.mode == 'np':
                obj = {"obj_part_indicies": object_part_idx,
                       "obj_score": objects_seed_score,
                       "obj_center": object_center,
                       "obj_sigma": object_prec_mat,
                       "object_id": object_count}
              elif self.mode == 'torch':
                obj = {"obj_part_indicies": object_part_idx,
                       "obj_score": objects_seed_score.cpu().numpy(),
                       "obj_center": object_center.cpu().numpy(),
                       "obj_sigma": object_prec_mat,
                       "object_id": object_count}
  
              results["objects"][str(cls_idx)].append(obj)
              

    return objects_seed, parts_seed, objects_offsets, parts_offsets, objects_sigma, parts_sigma, results

  def convert_results_to_coco(self, results: Dict) -> Tuple[Dict,Dict]:
    """将聚类结果转换为 COCO evaluator 可用的格式。"""
    boxes = []
    scores = []
    labels = []
    masks = []
    object_preds = {}

    part_boxes = []
    part_scores = []
    part_labels = []
    part_maks = []
    part_preds = {}

    for cls_id in results["objects"].keys():
      for obj in results["objects"][cls_id]:
        score = float(obj['obj_score'])
        scores.append(score)
        
        # 说明：这里 +1 是为了让 category_id 从 1 开始（COCO 习惯），
        # 但 cls_id 从 0 开始；目前类别数较少时可用，后续多类别需重新梳理
        label = int(cls_id) + 1
        labels.append(label)

        # 遍历当前 object 关联的所有 parts
        obj_mask = None
        for part_idx in obj["obj_part_indicies"]:
          # --- 收集该 part 的预测 ---
          part_mask = results["parts"][cls_id][part_idx]["part_mask"]
          if obj_mask is None:
            obj_mask = np.zeros(part_mask.shape[:2], dtype=np.uint8)
          elif obj_mask.shape[:2] != part_mask.shape[:2]:
            part_mask = cv2.resize(part_mask.astype(np.uint8), (obj_mask.shape[1], obj_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
          part_maks.append(part_mask)

          x_tl, y_tl, w, h = bounding_box_from_mask(part_mask)
          part_boxes.append([x_tl, y_tl, w, h])
          
          part_score = float(results["parts"][cls_id][part_idx]["part_score"])
          part_scores.append(part_score)

          part_labels.append(label)

          # 更新 object mask
          obj_mask += part_mask.astype(np.uint8)
        
        if obj_mask is None:
          obj_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        masks.append(obj_mask)

        x_top_left, y_top_left, box_width, box_height = bounding_box_from_mask(obj_mask)
        boxes.append([x_top_left, y_top_left, box_width, box_height])
        
    object_preds["boxes"] = boxes
    object_preds["scores"] = scores 
    object_preds["labels"] = labels
    object_preds["masks"] = masks

    part_preds["boxes"] = part_boxes
    part_preds["scores"] = part_scores 
    part_preds["labels"] = part_labels
    part_preds["masks"] = part_maks

    return object_preds, part_preds

  def draw_part_map(self, results: Dict, cls_idx: str) -> np.ndarray:
    """绘制所有预测 parts 的索引图。

    该图中每个 part 用连续的整数编号表示。

    Args:
        results (Dict): `self.cluster()` 的输出
        cls_idx (str): 需要绘制的类别索引

    Returns:
        np.ndarray: part 索引图
    """
    part_map = np.zeros((self.height, self.width), dtype=np.uint8)
  
    n_objs = len(results["objects"][cls_idx])
    part_counter = 0
    for i in range(n_objs):
      obj_part_ids = results["objects"][cls_idx][i]['obj_part_indicies']
      for obj_part_id in obj_part_ids:
        part_counter += 1
        part_mask = results["parts"][cls_idx][obj_part_id]['part_mask'].astype(np.uint8)
        part_map += (part_mask * part_counter)

    return part_map

class Visualizer():
  """可视化网络预测与聚类结果。"""
  def __init__(self, path_train_imgs, path_val_imgs, path_test_imgs, n_classes: int, colors: Dict, im_width: int, im_height: int, alpha: float=0.5):
    self.path_train_imgs = path_train_imgs
    self.path_val_imgs = path_val_imgs
    self.path_test_imgs = path_test_imgs
    self.n_classes = n_classes
    self.colors = colors
    self.status = None
    self.im_width = im_width
    self.im_height = im_height

    alpha = alpha

    # 计算图像对应的 matplotlib 画布尺寸（单位：英寸）
    dpi = plt.rcParams['figure.dpi']
    figsize = self.im_width / float(dpi), self.im_height / float(dpi)
    plt.rcParams['figure.figsize'] = figsize # 设置绘图默认尺寸

  def _get_image_dir(self) -> str:
    if self.status == 'train':
      return self.path_train_imgs
    if self.status == 'val':
      return self.path_val_imgs
    return self.path_test_imgs

  def _load_rgb_and_fg(self, name: str):
    """加载原图与前景掩码。"""
    img_dir = self._get_image_dir()
    rgb_path = os.path.join(img_dir, name + '.png')
    fg_path = os.path.join(img_dir, name.replace('_rgb', '_fg') + '.png')

    if os.path.isfile(rgb_path):
      img = skimage.io.imread(rgb_path)
      img = cv2.resize(img, (self.im_width, self.im_height), interpolation=cv2.INTER_LINEAR)
    else:
      img = np.zeros((self.im_height, self.im_width, 3), dtype=np.uint8)

    if img.ndim == 2:
      img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] > 3:
      img = img[:, :, :3]

    if os.path.isfile(fg_path):
      fg = np.array(Image.open(fg_path).convert('L'))
      fg = cv2.resize(fg, (self.im_width, self.im_height), interpolation=cv2.INTER_NEAREST)
      fg_mask = fg > 0
    else:
      fg_mask = np.ones((self.im_height, self.im_width), dtype=bool)

    return img, fg_mask

  def _sample_mask_points(self, mask: np.ndarray, keep_ratio: float=0.1):
    """从单个实例 mask 中随机采样一部分点，避免箭头图过密。"""
    ys, xs = np.where(mask > 0)
    n_points = ys.size
    if n_points == 0:
      return xs, ys

    sample_count = max(1, int(np.ceil(n_points * keep_ratio)))
    sample_count = min(sample_count, n_points)
    sample_ids = np.random.choice(n_points, size=sample_count, replace=False)
    return xs[sample_ids], ys[sample_ids]

  def set_status(self, status: str):
    """设置当前可视化数据来源（train/val/test）。"""
    status = status.lower()
    assert (status == 'train') or (status == "val") or (status == "test")

    self.status = status

  def plot_sigmas(self, path: str, name: str, objects_sigma_map: np.ndarray, parts_sigma_map: np.ndarray, alpha: float=1.0):
    """可视化 objects 与 parts 的 sigma 图。"""
    name = name.split(".")[0]

    # 读取输入图像
    if self.status == 'train':
      img_path = os.path.join(self.path_train_imgs, name + '.png')
    if self.status == 'val':
      img_path = os.path.join(self.path_val_imgs, name + '.png')
    if self.status == 'test':
      img_path = os.path.join(self.path_test_imgs, name + '.png')
    
    if os.path.isfile(img_path):
      img = skimage.io.imread(img_path)
      img = cv2.resize(img, (self.im_width, self.im_height), interpolation=cv2.INTER_LINEAR)
    else:
      img = np.zeros((self.im_height, self.im_width, 3), dtype=np.uint8)

    n_sigmas = objects_sigma_map.shape[0]
    assert n_sigmas == parts_sigma_map.shape[0]
    
    # --- objects ---
    for i in range(n_sigmas):
      fig_objects, ax_objects = plt.subplots(nrows=1, ncols=1)
      ax_objects.axis('off')
      # ax_objects.imshow(img, interpolation="bicubic")
      ax_objects.imshow(objects_sigma_map[i], alpha=alpha, interpolation="bicubic")

      path_object_sigmas = os.path.join(path, name + "_objects_sigmas_{:04d}.png".format(i))
      fig_objects.tight_layout()
      fig_objects.savefig(path_object_sigmas, transparent=True)
      plt.close(fig_objects)

    # --- parts ---
    for j in range(n_sigmas):
      fig_parts, ax_parts = plt.subplots(nrows=1, ncols=1)
      ax_parts.axis('off')
      # ax_parts.imshow(img, interpolation="bicubic")
      ax_parts.imshow(parts_sigma_map[j], alpha=alpha, interpolation="bicubic")

      path_part_sigmas = os.path.join(path, name + "_parts_sigmas_{:04d}.png".format(j))
      fig_parts.tight_layout()
      fig_parts.savefig(path_part_sigmas, transparent=True)
      plt.close(fig_parts)
    plt.close('all')

  def plot_seed(self, path: str, name: str, objects_seed_map: np.ndarray, parts_seed_map: np.ndarray, alpha: float=1.0):
    """可视化 objects 与 parts 的 seed 图。"""
    name = name.split(".")[0]

    # 读取输入图像
    if self.status == 'train':
      img_path = os.path.join(self.path_train_imgs, name + '.png')
    if self.status == 'val':
      img_path = os.path.join(self.path_val_imgs, name + '.png')
    if self.status == 'test':
      img_path = os.path.join(self.path_test_imgs, name + '.png')
    if os.path.isfile(img_path):
      img = skimage.io.imread(img_path)
    else:
      img = np.zeros((self.im_height, self.im_width, 3), dtype=np.uint8)

    # 数值范围检查
    objects_seed_max_val = np.max(objects_seed_map)
    objects_seed_min_val = np.min(objects_seed_map)
    parts_seed_max_val = np.max(parts_seed_map)
    parts_seed_min_val = np.min(parts_seed_map)
    assert  objects_seed_max_val <= 1, "encountered invalid value in seed map"
    assert  objects_seed_min_val >= 0, "encountered invalid value in seed map"
    assert  parts_seed_max_val <= 1, "encountered invalid value in seed map"
    assert  parts_seed_min_val >= 0, "encountered invalid value in seed map"

    # --- objects ---
    fig_objects, ax_objects = plt.subplots(nrows=1, ncols=self.n_classes)
    if self.n_classes > 1:
      for cls_idx in range(self.n_classes):
        ax_objects[cls_idx].axis('off')
        # ax_objects[cls_idx].imshow(img, interpolation="bicubic")
        ax_objects[cls_idx].imshow(objects_seed_map[cls_idx], vmin=0, vmax=1, alpha=alpha, interpolation="bicubic")
    else:
      ax_objects.axis('off')
      # ax_objects.imshow(img, interpolation="bicubic")
      ax_objects.imshow(objects_seed_map[0], vmin=0, vmax=1, alpha=alpha, interpolation="bicubic")

    path_object_seed = os.path.join(path, name + "_objects_seed.png")
    fig_objects.tight_layout()
    fig_objects.savefig(path_object_seed, transparent=True)

    # --- parts ---
    fig_parts, ax_parts = plt.subplots(nrows=1, ncols=self.n_classes)

    if self.n_classes > 1:
      for cls_idx in range(self.n_classes):
        ax_parts[cls_idx].axis('off')
        # ax_parts[cls_idx].imshow(img, interpolation="bicubic")
        ax_parts[cls_idx].imshow(parts_seed_map[cls_idx], vmin=0, vmax=1, alpha=alpha, interpolation="bicubic")
    else:
      ax_parts.axis('off')
      # ax_parts.imshow(img, interpolation="bicubic")
      ax_parts.imshow(parts_seed_map[0], vmin=0, vmax=1, alpha=alpha, interpolation="bicubic")

    path_part_seed = os.path.join(path, name + "_parts_seed.png")
    fig_parts.tight_layout()
    fig_parts.savefig(path_part_seed, transparent=True)
    plt.close('all')

  def plot_embeddings(self, path: str, name: str, results: Dict, part_offsets: np.ndarray, objects_offsets: np.ndarray, alpha: float=1.0):
    """可视化 objects 与 parts 的空间嵌入（embeddings）以及 offset。"""
    name = name.split(".")[0]

    img, fg_mask = self._load_rgb_and_fg(name)

    # --- part offsets: 保留原始 RGB 背景，只在叶片区域画箭头 ---
    fig, ax1 = plt.subplots(nrows=1, ncols=1)
    ax1.axis('off')
    ax1.imshow(img, interpolation="bicubic")

    parts_offsets_x = part_offsets[0]
    parts_offsets_y = part_offsets[1]
    for cls_idx in results["parts"].keys():
      for part in results["parts"][cls_idx]:
        part_mask = np.asarray(part["part_mask"]).astype(bool)
        sample_x, sample_y = self._sample_mask_points(part_mask, keep_ratio=0.01)
        if sample_x.size == 0:
          continue

        u = parts_offsets_x[sample_y, sample_x]
        v = parts_offsets_y[sample_y, sample_x]
        # 把偏移大小直接映射为箭头长度，方向保持不变
        scale = 20.0
        u = u * scale
        v = v * scale
        ax1.quiver(
          sample_x,
          sample_y,
          u,
          v,
          angles='xy',
          scale_units='xy',
          scale=1,
          color='red',
          width=0.004,
          headwidth=5.5,
          headlength=6.5,
          headaxislength=5.5,
          minlength=0.1,
          pivot='mid',
        )

    path_part_offsets = os.path.join(path, name + "_parts_offsets.png")
    fig.tight_layout(pad=0)
    fig.savefig(path_part_offsets, transparent=False, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    # --- part embeddings ---
    fig, ax1 = plt.subplots(nrows=1, ncols=1)
    ax1.imshow(img, alpha=0.0, interpolation="bicubic")
    ax1.axis('off')
    for cls_idx in results["parts"].keys():
      for part in results["parts"][cls_idx]:

        random_fc = (np.random.rand(), np.random.rand(), np.random.rand(), 0.15)
        random_ec = (random_fc[0], random_fc[1], random_fc[2], 1.0)

        # part 聚类点云
        part_embeddings_x = np.around(part["part_embeddings"][0] * self.im_height)
        part_embeddings_y = np.around(part["part_embeddings"][1] * self.im_height)
        ax1.scatter(part_embeddings_x, part_embeddings_y, s = 1, color = random_ec)

        # 原图坐标与空间嵌入之间的对应关系（用于调试/理解）
        part_coords_x = np.around(part["part_coordinates"][0] * self.im_height)
        part_coords_y = np.around(part["part_coordinates"][1] * self.im_height)
        sample_ids = np.random.choice(part_coords_x.size, 3)
        for sample_id in sample_ids:
          random_color = (np.random.rand(), np.random.rand(), np.random.rand(), 1)

        # 中心点
        part_center_x = int(np.round(part["part_center"][0] * self.im_height))
        part_center_y = int(np.round(part["part_center"][1] * self.im_height))
        part_center = patches.Circle((part_center_x, part_center_y), radius=3, facecolor=self.colors[cls_idx], edgecolor="none")
        ax1.add_patch(part_center)

        # 椭圆（由 sigma 决定）
        part_ellip_height, part_ellip_width, part_ellip_angle, v1, v2 = part["part_sigma"].get_ellipse_params()
        part_ellip = patches.Ellipse((part_center_x, part_center_y), width=2*(part_ellip_width), height=2*(part_ellip_height), angle=-part_ellip_angle * (180/np.pi), facecolor="none", edgecolor=self.colors[cls_idx], linestyle='--', linewidth=2)
        ax1.add_patch(part_ellip)

    path_part_embeddings = os.path.join(path, name + "_parts_embeddings.png")
    fig.tight_layout()
    fig.savefig(path_part_embeddings, transparent=True)
    plt.close('all')

    # --- object offsets: 同样按原图背景画箭头 ---
    fig, ax1 = plt.subplots(nrows=1, ncols=1)
    ax1.axis('off')
    ax1.imshow(img, interpolation="bicubic")

    objects_offsets_x = objects_offsets[0]
    objects_offsets_y = objects_offsets[1]
    sample_x, sample_y = self._sample_mask_points(fg_mask, keep_ratio=0.05)
    if sample_x.size > 0:
      u = objects_offsets_x[sample_y, sample_x]
      v = objects_offsets_y[sample_y, sample_x]
      # 把偏移大小直接映射为箭头长度，方向保持不变
      scale = 20.0
      u = u * scale
      v = v * scale
      ax1.quiver(
        sample_x,
        sample_y,
        u,
        v,
        angles='xy',
        scale_units='xy',
        scale=1,
        color='red',
        width=0.004,
        headwidth=5.5,
        headlength=6.5,
        headaxislength=5.5,
        minlength=0.1,
        pivot='mid',
      )

    path_obj_offsets = os.path.join(path, name + "_objects_offsets.png")
    fig.tight_layout(pad=0)
    fig.savefig(path_obj_offsets, transparent=False, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    fig, ax1 = plt.subplots(nrows=1, ncols=1)
    ax1.imshow(img, alpha=0.0, interpolation="bicubic")
    ax1.axis('off')

    for cls_idx in results["objects"].keys():
      for obj in results["objects"][cls_idx]:
        obj_color_random = "#{:06x}".format(random.randint(0, 0xFFFFFF))
        for part_idx in obj["obj_part_indicies"]:
          obj_part_embeddings = results["parts"][cls_idx][part_idx]["object_embeddings"]
          obj_part_embeddings_x = np.around(obj_part_embeddings[0] * self.im_height)
          obj_part_embeddings_y = np.around(obj_part_embeddings[1] * self.im_height)
          ax1.scatter(obj_part_embeddings_x, obj_part_embeddings_y, s = 1, color=obj_color_random, zorder=0)

        obj_center_x = int(np.round(obj["obj_center"][0] * self.im_height))
        obj_center_y = int(np.round(obj["obj_center"][1] * self.im_height))
        obj_center = patches.Circle((obj_center_x, obj_center_y), radius=3, facecolor=self.colors[cls_idx], edgecolor="none")
        ax1.add_patch(obj_center)

        obj_ellip_height, obj_ellip_width, obj_ellip_angle, v1, v2 = obj["obj_sigma"].get_ellipse_params()
        obj_ellip = patches.Ellipse((obj_center_x, obj_center_y), width=2*(obj_ellip_width), height=2*(obj_ellip_height), angle=-obj_ellip_angle * (180/np.pi), facecolor="none", edgecolor=self.colors[cls_idx], linestyle='--', linewidth=2)
        ax1.add_patch(obj_ellip)

      path_obj_embeddings = os.path.join(path, name + "_objects_embeddings.png")
      fig.tight_layout()
      fig.savefig(path_obj_embeddings, transparent=True)
      plt.close('all')

  def plot_instances(self, path: str, name: str, results: Dict, alpha: float=0.75):
    """可视化预测得到的 object 与 part 实例。"""
    name = name.split(".")[0]

    # 读取输入图像
    if self.status == 'train':
      img_path = os.path.join(self.path_train_imgs, name + '.png')
    if self.status == 'val':
      img_path = os.path.join(self.path_val_imgs, name + '.png')
    if self.status == 'test':
      img_path = os.path.join(self.path_test_imgs, name + '.png')
    img = skimage.io.imread(img_path)
    img = cv2.resize(img, (self.im_width, self.im_height), interpolation=cv2.INTER_LINEAR)

    # --- parts ---
    fig, ax1 = plt.subplots(nrows=1, ncols=1)

    for cls_idx in results["parts"].keys():
      for part in results["parts"][cls_idx]:
        # mask（实例轮廓）
        cnts = get_contours(part["part_mask"])
        random_fc = (np.random.rand(), np.random.rand(), np.random.rand(), 0.15)
        random_ec = (random_fc[0], random_fc[1], random_fc[2], 1.0)
        for cnt in cnts:
          polygon = np.array(cnt).reshape(-1, 2)
          poly = patches.Polygon(polygon, color=random_ec, fill=True, edgecolor=None)
          ax1.add_patch(poly)

    ax1.axis('off')
    ax1.imshow(img, interpolation="bicubic")
    # ax1.imshow(parts_canvas, alpha=alpha)
    path_parts = os.path.join(path, name + "_parts.png")
    fig.tight_layout()
    fig.savefig(path_parts, transparent=True)
    plt.close('all')

    # --- objects ---
    fig, ax1 = plt.subplots(nrows=1, ncols=1)
    
    for cls_idx in results["objects"].keys():
      for obj in results["objects"][cls_idx]:
        objects_canvas = np.zeros((self.im_height, self.im_width), dtype=np.uint8)

        # 遍历该 object 关联的所有 parts
        for idx, part_idx in enumerate(obj["obj_part_indicies"]):
          objects_canvas += (results["parts"][cls_idx][part_idx]["part_mask"].astype(np.uint8) * (idx + 1))
        
        # mask（实例轮廓）
        cnts = get_contours(objects_canvas)
        random_fc = (np.random.rand(), np.random.rand(), np.random.rand(), 0.15)
        random_ec = (random_fc[0], random_fc[1], random_fc[2], 1.0)
        for cnt in cnts:
          polygon = np.array(cnt).reshape(-1, 2)
          poly = patches.Polygon(polygon, color=random_ec, fill=True, edgecolor=None)
          ax1.add_patch(poly)

        # bbox（边界框）
        # x_tl, y_tl, w, h = bounding_box_from_mask(objects_canvas)
        # rect = patches.Rectangle((x_tl, y_tl), w , h, facecolor='none', ec=random_ec, linewidth=1)
        # ax1.add_patch(rect)

    ax1.axis('off')
    ax1.imshow(img, interpolation="bicubic")
    # ax1.imshow(objects_canvas, alpha=alpha)
    path_obj = os.path.join(path, name + "_objects.png")
    fig.tight_layout()
    fig.savefig(path_obj, transparent=True)
    plt.close('all')

class TensorboardLogger():
  """TensorBoard 记录器。"""
  def __init__(self, log_path: str, log_dir: str):
    """构造函数。

    Args:
        log_path (str): 日志根目录
        log_dir (str): 子目录名，例如 'train' 或 'val'
    """
    self.path = os.path.join(log_path, log_dir)
    self.writer = SummaryWriter(self.path)

  def dump(self, info: Dict[str, float], epoch: int):
    """向 TensorBoard 写入标量数据。

    Args:
        info (Dict[str, float]): 标量数据字典
        epoch (int): global_step
    """
    for key, value in info.items():
        self.writer.add_scalar(key, value, epoch)

    # TODO: 这里目前不可用，可能是 tensorboard 版本过旧
    # self.writer.flush()

class AverageMeter(object):
  """用于统计并保存当前值与平均值。"""

  def __init__(self):
    self.reset()

  def reset(self):
    self.val = 0
    self.avg = 0
    self.sum = 0
    self.count = 0

  def update(self, val, n=1):
    self.val = val
    self.sum += val * n
    self.count += n
    self.avg = self.sum / self.count

def nms(seed: torch.Tensor, kernel: int=1) -> torch.Tensor:
  """非极大值抑制（NMS）。

  Args:
      seed (torch.Tensor): 输入张量 (N, C, H, W)
      kernel (int, optional): max pool 的卷积核大小，默认 1

  Returns:
      torch.Tensor: 应用 NMS 之后的张量 (N, C, H, W)
  """
  converted_from_np = False
  if isinstance(seed, np.ndarray):
    seed = torch.Tensor(seed)
    converted_from_np = True

  pad = (kernel - 1) // 2

  hmax = nn.functional.max_pool2d(seed, (kernel, kernel), stride=1, padding=pad)

  keep = (hmax == seed).float()

  if converted_from_np:
    seed = seed.numpy()
    keep = keep.numpy()

  return seed * keep