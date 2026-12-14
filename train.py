"Two-stage training and checkpoint evaluation for the paper Full model."
import json
import os
import random
import shutil

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import report_config
import train_config
from criterions.metric_loss import build_metric_criteria, compute_metric_losses
from criterions.my_loss import SpatialEmbLoss
from checkpoint_storage import atomic_torch_save, save_selected_checkpoint
from datasets import get_dataset
from models import get_model
from utils import coco_eval, coco_utils
from utils.eval_lsc import compute_lsc_metrics, extract_coco_table, summarize_lsc_metrics, write_table2_csv
from utils.myutils import AverageMeter, TensorboardLogger
from utils.parts_only_cluster import PartsOnlyCluster

def configure_reproducibility(seed_config):
    """Configure random generators while preserving a speed/reproducibility switch."""
    config = seed_config or {}
    if not config.get("enabled", False):
        return None

    seed = int(config.get("seed", 3407))
    deterministic = bool(config.get("deterministic", False))
    benchmark = bool(config.get("benchmark", True)) and not deterministic
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark
    print(f"[reproducibility] seed={seed}, deterministic={deterministic}, benchmark={benchmark}")
    return seed


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# cuDNN 默认设置在 main() 中根据 seed_config 决定。

# ---------------------------------------------------------------------------
# 全局变量：由 main() 初始化，train()/val() 直接读取，避免层层传参
# ---------------------------------------------------------------------------
args = None                    # train_config 中的超参字典
report_args = None             # report_config 中的聚类/可视化超参
device = None                  # cuda:0 或 cpu
train_dataset_it = None        # 训练集 DataLoader
val_dataset_it = None          # 验证集 DataLoader
coco_parts_val_dataset = None  # 验证集转 COCO API 格式，供 CocoEvaluator 使用
model = None                   # BranchedERFNet 等分割网络
criterion = None               # SpatialEmbLoss（空间嵌入 + seed 损失）
optimizer = None               # Adam
scheduler = None               # LambdaLR，按 epoch 衰减学习率
cluster = None                 # PartsOnlyCluster：把网络输出聚类成叶片实例 mask
tb_train_logger = None         # TensorBoard 训练日志
tb_val_logger = None           # TensorBoard 验证日志
start_epoch = 0                # resume 时从 checkpoint epoch+1 继续
best_iou = 0                   # 验证集历史最佳 part IoU（保留原逻辑，不改动）
best_sbd = 0                   # 验证集历史最佳 SBD，用于保存 best_sbd 模型与预测值
resume = False                 # 是否从 checkpoint 恢复
optim_state_dict = None        # resume 时恢复的优化器状态
scheduler_state_dict = None    # 同阶段 resume 时恢复的调度器状态

# [METRIC-PHASE2/3] metric 损失模块；对应 w 为 0 或未启用时为 None
metric_disc_criterion = None
metric_con_criterion = None
metric_triplet_criterion = None

# TensorBoard 每个 epoch 结束时写入的汇总指标
train_info = {
    "loss": 0,
    "loss/spatial": 0,
    "loss/disc": 0,
    "loss/con": 0,
    "loss/tri": 0,
    "iou/part_iou": 0,
    "lr": None,
}
val_info = {
    "loss": 0,
    "loss/spatial": 0,
    "loss/disc": 0,
    "loss/con": 0,
    "loss/tri": 0,
    "iou/part_iou": 0,
    "sbd": 0,  # 中文注释：验证集平均 SBD，训练时直接输出
}


def lambda_(epoch):
    """LambdaLR 的学习率乘子：lr = base_lr * lambda_(epoch)。

    公式 (1 - epoch/n_epochs)^0.9：前期 lr 接近 base_lr，后期快速下降。
    注意 scheduler.step(epoch) 传入的是当前 epoch 编号。
    """
    return pow((1 - ((epoch) / args["n_epochs"])), 0.9)


def _set_module_trainable(module, trainable):
    """统一设置模块是否参与训练，并同步 BN/Dropout 模式。"""
    for param in module.parameters():
        param.requires_grad = trainable
    if trainable:
        module.train()
    else:
        module.eval()


def _is_mamba_encoder(encoder):
    return hasattr(encoder, "backbone") and hasattr(encoder, "lateral") and hasattr(encoder, "fuse")


def _configure_phased_training(model, train_phase):
    """配置训练阶段。

    主流程现在只建议两步：
      1) phase1_gaussian / warmup：冻结 seed 分支，先让 backbone + decoder0 适配任务；
      2) phase2_seed：冻结 encoder + decoder0，只训练 seed 分支。

    说明：
      - 你现在更关心保住第一阶段的 part IoU，所以第二阶段采用 seed-only。
      - phase3_joint 仍保留为“直接全量训练”的对照组，但默认不用。
    """
    _set_module_trainable(model, True)

    warmup_phases = {"phase1_gaussian", "phase1", "warmup"}
    joint_phases = {"phase3_joint", "joint", "full"}
    seed_only_phases = {"phase2_seed", "seed_only", "phase2_joint"}

    if train_phase in warmup_phases:
        # 第一阶段：冻结 seed，让 backbone + decoder0 先把几何/embedding 学稳。
        if len(model.decoders) > 1:
            _set_module_trainable(model.decoders[1], False)
        print("  -> warmup: freeze seed decoder, train backbone + decoder0")

    elif train_phase in seed_only_phases:
        # 第二阶段：只训练 seed，保住第一阶段已经学好的 part 分割表示。
        _set_module_trainable(model.encoder, False)
        _set_module_trainable(model.decoders[0], False)
        if len(model.decoders) > 1:
            _set_module_trainable(model.decoders[1], True)
        print("  -> seed-only: freeze encoder + decoder0, train seed decoder only")

    elif train_phase in joint_phases:
        print("  -> joint: all parameters unfrozen for final fine-tuning")

    else:
        print(f"  -> unknown train_phase='{train_phase}', fallback to joint training")


def main():
    """训练入口：完成环境搭建并启动 epoch 循环。"""
    global args, report_args, device, train_dataset_it, val_dataset_it
    global coco_parts_val_dataset, model, criterion, optimizer, scheduler
    global cluster, tb_train_logger, tb_val_logger, start_epoch
    global best_iou, best_sbd, resume, optim_state_dict, scheduler_state_dict
    global metric_disc_criterion, metric_con_criterion, metric_triplet_criterion

    # ---------- 1. 加载配置 ----------
    args = train_config.get_args()
    report_args = report_config.get_args()
    train_phase = args.get("train_phase", "phase1_gaussian")
    phase_config = args.get("phases", {}).get(train_phase, {})
    if phase_config:
        args["lr"] = phase_config.get("lr", args["lr"])
        args["n_epochs"] = phase_config.get("n_epochs", args["n_epochs"])
        args["loss_w"] = phase_config.get("loss_w", args["loss_w"])
        print(f"[phase config] phase={train_phase}, lr={args['lr']}, epochs={args['n_epochs']}")
    seed = configure_reproducibility(args.get("seed_config"))
    data_generator = torch.Generator()
    if seed is not None:
        data_generator.manual_seed(seed)

    if args["save"] and not os.path.exists(args["save_dir"]):
        os.makedirs(args["save_dir"])

    device = torch.device("cuda:0" if args["cuda"] else "cpu")

    # ---------- 2. 数据集与 DataLoader ----------
    # 单株版 batch 内每张图仅一株；parts_instances 为叶片实例 id 图，parts_labels 为语义标签
    if not args['only_eval']:
        train_dataset = get_dataset(args["train_dataset"]["name"], args["train_dataset"]["kwargs"])
        if len(train_dataset) < args['train_dataset']['batch_size']:
            raise ValueError('Training data must contain at least one complete batch.')
        train_dataset_it = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args["train_dataset"]["batch_size"],
            shuffle=True,
            drop_last=True,   # 丢弃不足一个 batch 的尾部，避免 BN 统计不稳定
            num_workers=args["train_dataset"]["workers"],
            pin_memory=True if args["cuda"] else False,
            worker_init_fn=seed_worker if seed is not None else None,
            generator=data_generator if seed is not None else None,
        )

    val_dataset = get_dataset(args["val_dataset"]["name"], args["val_dataset"]["kwargs"])
    if not len(val_dataset):
        raise ValueError('Validation data must contain at least one RGB/mask/label triplet.')
    val_dataset_it = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args["val_dataset"]["batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=args["val_dataset"]["workers"],
        pin_memory=True if args["cuda"] else False,
        worker_init_fn=seed_worker if seed is not None else None,
        generator=data_generator if seed is not None else None,
    )

    # COCO 格式标注供验证阶段 CocoEvaluator 计算 bbox/segm AP
    print("Converting Dataset to COCO ... ")
    coco_parts_val_dataset = coco_utils.convert_parts_to_coco_api(val_dataset_it.dataset)

    # ---------- 3. 模型 ----------
    model = get_model(args["model"]["name"], args["model"]["kwargs"])
    print(f"[model] encoder_type={args['model']['kwargs'].get('encoder_type', 'erfnet')}, "
          f"mamba_variant={args['model']['kwargs'].get('mamba_variant', 'n/a')}, "
          f"mamba_fuse_stage={args['model']['kwargs'].get('mamba_fuse_stage', 'n/a')}")

    # 输出为 offset(2) + sigma(n_sigma) + seed(n_seed) + metric embedding(E)。
    embedding_dim = int(args.get("metric_embedding_dim", 0))
    model.init_output(args["loss_opts"]["n_sigma"], embedding_dim=embedding_dim)

    # ---------- 3.5 训练阶段控制 ----------
    # 主训练只走两阶段：
    #   1) phase1_gaussian -> warmup，先冻结 seed 分支
    #   2) phase2_seed     -> 冻结 encoder + decoder0，只训练 seed
    # phase3_joint 仅作为“直接全量训练”的对照组，一般不启用。
    train_phase = args.get("train_phase", "phase1_gaussian")
    print(f"[训练阶段] 当前阶段：{train_phase}")

    _configure_phased_training(model, train_phase)
    # 统计可训练参数量，打印一下方便确认
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  -> 可训练参数：{trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.1f}%)")

    # ---------- 4. 空间嵌入损失（始终启用） ----------
    # SpatialEmbLoss 只读前 6 个几何/seed 通道，embedding 通道由 metric_adapter 读取。
    criterion = SpatialEmbLoss(
        **args["loss_opts"],
        **args["image"],
        n_classes=args["model"]["kwargs"]["num_classes"][1],
        sigma_scale=args["sigma_scale"],
        alpha_scale=args["alpha_scale"],
    )

    # ---------- 5. [METRIC-PHASE2/3] 可选 metric 损失 ----------
    metric_disc_criterion = None
    metric_con_criterion = None
    metric_triplet_criterion = None
    w_metric = float(args.get("loss_w", {}).get("w_metric", 0))
    metric_opts = args.get("metric_loss_opts", {})
    max_pts = int(metric_opts.get("max_points_per_image", 6144))

    # 需同时满足：embedding 维数 > 0 且对应权重 > 0
    enable_disc = embedding_dim > 0 and w_metric > 0
    if enable_disc:
        metric_disc_criterion, metric_con_criterion, metric_triplet_criterion = build_metric_criteria(
            metric_opts,
            enable_disc=enable_disc,
        )
        print(
            f"[METRIC-PHASE3] E={embedding_dim}, pts={max_pts}, "
        )

    # ---------- 6. 可选：从 checkpoint 恢复 ----------
    start_epoch = 0
    best_iou = 0
    best_sbd = 0  # 中文注释：单独记录历史最佳 SBD，避免影响原有 best_iou 逻辑
    resume = False
    optim_state_dict = None
    scheduler_state_dict = None
    current_phase = args.get("train_phase", "phase3_joint")

    if args["resume_path"] is not None:
        state = torch.load(args['resume_path'], map_location='cpu', weights_only=True)
        model.load_state_dict(state['model_state_dict'], strict=True)

        # ---------- 关键：判断是不是跨阶段 resume ----------
        # 如果 checkpoint 里的 train_phase 和当前不一样，说明是切换阶段了
        # 这时候要重置 epoch 计数、best 指标、优化器状态，从零开始新阶段
        checkpoint_phase = state.get("train_phase", None)
        if checkpoint_phase is not None and checkpoint_phase != current_phase:
            print(f"\n[阶段切换] 检测到训练阶段变化：{checkpoint_phase} → {current_phase}")
            print("  -> 重置 epoch 计数为 0")
            print("  -> 重置 best_iou / best_sbd 为 0")
            print("  -> 不加载优化器状态（参数组已变化，重新初始化）")
            start_epoch = 0
            best_iou = 0
            best_sbd = 0
            optim_state_dict = None  # 不加载优化器状态
            scheduler_state_dict = None
        else:
            # 同阶段内的断点续训：正常恢复 epoch、best 指标、优化器状态
            start_epoch = state["epoch"] + 1
            best_iou = float(state.get("best_iou", 0))
            best_sbd = float(state.get("best_sbd", 0))
            optim_state_dict = state.get("optim_state_dict", None)
            scheduler_state_dict = state.get("scheduler_state_dict", None)
            print(f"Resuming model from {args['resume_path']} (epoch {state['epoch']})")

        resume = True

    model = model.to(device)
    criterion = criterion.to(device)

    # metric 损失模块较小，通常不包 DataParallel；compute 内按 batch 逐图处理
    if metric_disc_criterion is not None:
        metric_disc_criterion = metric_disc_criterion.to(device)
    if metric_con_criterion is not None:
        metric_con_criterion = metric_con_criterion.to(device)
    if metric_triplet_criterion is not None:
        metric_triplet_criterion = metric_triplet_criterion.to(device)

    # ---------- 8. 优化器与学习率调度 ----------
    # 只把 requires_grad=True 的参数传给优化器，冻结的参数不参与更新。
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args["lr"],
        weight_decay=args["w_decay"],
    )

    if resume and optim_state_dict is not None:
        try:
            optimizer.load_state_dict(optim_state_dict)
        except ValueError as e:
            # 阶段切换时参数组数量可能对不上，跳过优化器状态恢复
            print(f"[警告] 优化器状态恢复失败（可能是训练阶段切换导致参数不匹配），跳过：{e}")
            print("  -> 将使用新的学习率重新开始优化")

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_)
    if resume and scheduler_state_dict is not None:
        scheduler.load_state_dict(scheduler_state_dict)
        restored_lrs = scheduler.get_last_lr()
        if len(restored_lrs) != len(optimizer.param_groups):
            raise ValueError("Optimizer/scheduler parameter groups differ on resume.")
        for group, lr in zip(optimizer.param_groups, restored_lrs):
            group["lr"] = lr

    # ---------- 9. 聚类器（验证/导出预测时用，不参与反向传播） ----------
    cluster = PartsOnlyCluster(
        "np",
        report_args["width"],
        report_args["height"],
        report_args["n_classes"],
        report_args["n_sigma"],
        report_args["sigma_scale"],
        report_args["alpha_scale"],
        report_args["parts_area_thres"],
        report_args["parts_score_thres"],
        report_args["apply_offsets"],
        report_args.get("nms_kernel", 1),
        report_args.get("prob_thres", 0.5),
    )

    tb_train_logger = TensorboardLogger(args["log_dir"], "train")
    tb_val_logger = TensorboardLogger(args["log_dir"], "val")

    # ---------- 10. 仅评估模式（不训练） ----------
    if args["only_eval"]:
        print("=> Only evaluate model - no training")
        val(epoch=-1, device=device, only_eval=True)
        print("===> val loss: {:.2f}".format(val_info["loss"]))
        return

    # ---------- 11. 训练主循环 ----------
    print("=> Start to train the network")
    for epoch in range(start_epoch, args["n_epochs"]):
        print(f"Starting epoch {epoch}")

        train(epoch, device)
        val(epoch, device)
        scheduler.step(epoch)

        tb_train_logger.dump(train_info, epoch)
        tb_val_logger.dump(val_info, epoch)

        # ---------- 打印当前 epoch 各项指标 ----------
        train_phase = args.get("train_phase", "phase3_joint")
        print(f"\n[Epoch {epoch}] 训练阶段：{train_phase}")
        print("  train loss:     {:.4f}".format(train_info["loss"]))
        print("  val loss:       {:.4f}".format(val_info["loss"]))
        print("  val part_iou:   {:.4f}".format(val_info.get("iou/part_iou", 0)))

        # SBD 在阶段一时仅供参考（seed 还没训好，聚类不准）
        val_sbd = val_info.get("sbd", 0)
        if train_phase == "phase1_gaussian":
            print("  val sbd:        {:.4f} （阶段一仅供参考，不作为最佳判据）".format(val_sbd))
        else:
            print("  val sbd:        {:.4f}".format(val_sbd))

        # ---------- 根据训练阶段，选择不同的“最佳模型”判据 ----------
        val_parts_iou = val_info.get("iou/part_iou", 0)
        best_pred_after_epoch = args.get("best_pred_after_epoch", 0)

        if train_phase == "phase1_gaussian":
            # ================================================================
            # 阶段一：几何/前景预热
            # 目标：先把前景区域学稳，所以以 part_iou 为主
            # ================================================================
            is_best = val_parts_iou > best_iou
            is_best_sbd = False
            best_iou = max(val_parts_iou, best_iou)

            if is_best:
                print(f"  ✨ 刷新历史最佳 part_iou：{best_iou:.4f}")

        elif train_phase == "phase2_seed":
            # ================================================================
            # 阶段二：seed/embedding 分离前景背景 + 实例
            # 目标：最终聚类效果，所以以 SBD 为主
            # ================================================================
            is_best = False
            is_best_sbd = val_sbd > best_sbd
            best_sbd = max(val_sbd, best_sbd)

            if is_best_sbd:
                print(f"  ✨ 刷新历史最佳 SBD：{best_sbd:.4f}")

            if is_best_sbd and (epoch >= best_pred_after_epoch):
                val(epoch, device, only_eval=True, save_tag="best_sbd", overwrite=True)

        else:  # phase3_joint
            # ================================================================
            # 阶段三：联合微调
            # 目标：最终效果，仍然以 SBD 为主，part_iou 作为辅助参考
            # ================================================================
            is_best = val_parts_iou > best_iou
            is_best_sbd = val_sbd > best_sbd
            best_iou = max(val_parts_iou, best_iou)
            best_sbd = max(val_sbd, best_sbd)

            if is_best:
                print(f"  ✨ 刷新历史最佳 part_iou：{best_iou:.4f}")
            if is_best_sbd:
                print(f"  ✨ 刷新历史最佳 SBD：{best_sbd:.4f}")

            if is_best_sbd and (epoch >= best_pred_after_epoch):
                val(epoch, device, only_eval=True, save_tag="best_sbd", overwrite=True)

        # ---------- 保存 checkpoint ----------
        # 保存条件：刷新最佳 或 每隔 report_epoch 定期保存
        should_save = (
            args["save"]
            and (
                is_best
                or is_best_sbd
                or ((epoch % args["report_epoch"] == 0) and (epoch > 0))
            )
        )

        if should_save:
            # 决定 checkpoint 文件名前缀
            if is_best_sbd:
                ckpt_name = "best_sbd"
            elif is_best:
                ckpt_name = "best_iou"
            else:
                ckpt_name = "checkpoint"

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optim_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "model_variant": args["model"]["kwargs"].get("mamba_variant"),
                # 把历史 best 指标一起存进去，断点续训时才能正确比较
                "best_iou": best_iou,
                "best_sbd": best_sbd,
                "train_phase": train_phase,  # 记录当前训练阶段
            }
            save_checkpoint(state, epoch=epoch, is_best=is_best, name=ckpt_name)

        if args["save"]:
            last_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optim_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_iou": best_iou,
                "best_sbd": best_sbd,
                "train_phase": train_phase,
                "model_variant": args["model"]["kwargs"].get("mamba_variant"),
            }
            # 临时文件成功落盘后替换，失败时保留上一轮完整last。
            atomic_torch_save(last_state, os.path.join(args["save_dir"], f"{train_phase}_last.pth"))


def train(epoch, device):
    """训练一个 epoch。

    每个 batch：
      1. 前向得到 outputs（6+E 通道）
      2. SpatialEmbLoss -> L_spatial
      3. 若启用 metric：compute_metric_losses -> L_disc / L_con / L_tri
      4. 加权求和 backward + step
    """
    loss_meter = AverageMeter()
    loss_spatial_meter = AverageMeter()
    loss_disc_meter = AverageMeter()
    loss_con_meter = AverageMeter()
    loss_tri_meter = AverageMeter()
    iou_meter_parts = AverageMeter()

    train_phase = args.get("train_phase", "phase3_joint")
    w_metric = float(args.get("loss_w", {}).get("w_metric", 0))
    emb_dim = int(args.get("metric_embedding_dim", 0))
    max_instances = int(args.get("metric_loss_opts", {}).get("max_instances", 24))
    metric_opts = args.get("metric_loss_opts", {})
    max_points = int(metric_opts.get("max_points_per_image", 6144))
    background_ratio = float(metric_opts.get("background_ratio", 0.5))
    n_sigma = args["loss_opts"]["n_sigma"]
    n_seed = args["model"]["kwargs"]["num_classes"][1]  # parts seed 类别数

    if args["cuda"]:
        torch.cuda.empty_cache()

    model.train()
    raw_model = model
    if args.get("train_phase") in {"phase2_seed", "seed_only", "phase2_joint"}:
        raw_model.encoder.eval()
        # decoder0 整体冻结，设为 eval 模式（layers + geometry_head + embedding_head）
        raw_model.decoders[0].eval()
    for param_group in optimizer.param_groups:
        print("learning rate: {}".format(param_group["lr"]))

    for sample in tqdm(train_dataset_it):
        img = sample["image"].to(device)
        # squeeze(1)：DataLoader 可能在实例维上多一维 [B,1,H,W] -> [B,H,W]
        parts_instances = sample["parts_instances"].squeeze(1).to(device)
        parts_labels = sample["parts_labels"].squeeze(1).to(device)
        fg_mask = sample.get("fg_mask")
        if fg_mask is not None:
            fg_mask = fg_mask.to(device)
            if fg_mask.dim() == 4:
                fg_mask = fg_mask.squeeze(1)

        outputs = model(img)

        # --- baseline：SpatialEmbLoss（my_loss 只读 outputs 前 6 通道）---
        loss_spatial = criterion(
            outputs,
            parts_instances,
            parts_labels,
            w_inst=(0 if train_phase == "phase2_seed" else args["loss_w"]["w_inst"]),
            w_var=(0 if train_phase == "phase2_seed" else args["loss_w"]["w_var"]),
            w_seed=(0 if train_phase == "phase1_gaussian" else args["loss_w"]["w_seed"]),
            w_offset=(0 if train_phase == "phase2_seed" else args["loss_w"]["w_offset"]),
            iou=True,
            iou_meter_parts=iou_meter_parts,
        )
        loss_spatial = loss_spatial.mean()
        loss = loss_spatial

        # --- [METRIC-PHASE2/3] 叠加 metric 分项 ---
        use_metric = (
            metric_disc_criterion is not None
            or metric_con_criterion is not None
            or metric_triplet_criterion is not None
        ) and emb_dim > 0
        if use_metric:
            # 从 embedding 通道采样像素点，分别算 Disc / Con / Tri
            loss_disc, loss_con, loss_tri = compute_metric_losses(
                metric_disc_criterion,
                metric_con_criterion,
                metric_triplet_criterion,
                outputs,
                parts_instances,
                fg_mask,
                n_sigma,
                n_seed,
                emb_dim,
                max_instances=max_instances,
                max_points_per_image=max_points,
                background_ratio=background_ratio,
            )
            if metric_disc_criterion is not None and w_metric > 0:
                loss = loss + w_metric * loss_disc
            loss_disc_meter.update(loss_disc.item())
            loss_con_meter.update(loss_con.item())
            loss_tri_meter.update(loss_tri.item())
        else:
            loss_disc_meter.update(0.0)
            loss_con_meter.update(0.0)
            loss_tri_meter.update(0.0)

        loss_spatial_meter.update(loss_spatial.item())
        loss_meter.update(loss.item())

        optimizer.zero_grad()
        loss.backward()
        # SSM/选择性扫描模型标配：限制全局梯度范数，防止单个 batch 的大梯度把权重冲成 NaN
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 以下为调试用的预测 dump，默认关闭（if False）
        if False:
            batch_size = img.shape[0]
            path_to_dir = os.path.join(args["log_dir"], "reports", "train", "{:04d}".format(epoch))
            os.makedirs(path_to_dir, exist_ok=True)

            for j in range(batch_size):
                im_filename, _ = os.path.basename(sample["im_name"][j]).split(".")
                im_predictions = outputs[j].detach().cpu().numpy()
                im_predictions.tofile(os.path.join(path_to_dir, im_filename + ".pred"))

                with open(os.path.join(path_to_dir, im_filename + ".meta"), "w") as ostream:
                    channels = im_predictions.shape[0]
                    im_height = im_predictions.shape[1]
                    im_width = im_predictions.shape[2]
                    dtype = im_predictions.dtype
                    ostream.write("{:d}\n{:d}\n{:d}\n{}".format(channels, im_height, im_width, dtype))

    # 写入全局 train_info，供 main() 打 TensorBoard
    train_info["loss"] = loss_meter.avg
    train_info["loss/spatial"] = loss_spatial_meter.avg
    train_info["loss/disc"] = loss_disc_meter.avg
    train_info["loss/con"] = loss_con_meter.avg
    train_info["loss/tri"] = loss_tri_meter.avg
    train_info["iou/part_iou"] = iou_meter_parts.avg
    train_info["lr"] = optimizer.param_groups[0]["lr"]


def val(epoch, device, only_eval=False, save_tag=None, overwrite=False):
    """验证一个 epoch（或仅评估）。

    参数：
      only_eval: True 时不参与训练循环，只跑验证（如 only_eval 配置或 best 重跑）
      save_tag:  预测结果子目录名，如 "best"；None 则用 epoch 四位编号
      overwrite: True 时先清空 save_tag 目录再写入（避免 best 目录混入旧 epoch 文件）

    除 loss 外，在需要保存预测时还会：
      - cluster 聚类 -> COCO 结果 -> CocoEvaluator AP
      - 计算 LSC 表型指标 table2
    """
    loss_meter = AverageMeter()
    loss_spatial_meter = AverageMeter()
    loss_disc_meter = AverageMeter()
    loss_con_meter = AverageMeter()
    loss_tri_meter = AverageMeter()
    iou_meter_parts = AverageMeter()
    lsc_per_image = []           # 每张图的 LSC 表型指标，最后汇总写 CSV
    sbd_meter = AverageMeter()   # 中文注释：单独统计 SBD，方便训练过程中打印和选 best_sbd
    cleared_output_dir = False   # overwrite 时只 rmtree 一次
    train_phase = args.get("train_phase", "phase3_joint")

    w_metric = float(args.get("loss_w", {}).get("w_metric", 0))
    emb_dim = int(args.get("metric_embedding_dim", 0))
    metric_opts = args.get("metric_loss_opts", {})
    max_instances = int(metric_opts.get("max_instances", 24))
    max_points = int(metric_opts.get("max_points_per_image", 6144))
    background_ratio = float(metric_opts.get("background_ratio", 0.5))
    n_sigma = args["loss_opts"]["n_sigma"]
    n_seed = args["model"]["kwargs"]["num_classes"][1]

    if args["cuda"]:
        torch.cuda.empty_cache()

    model.eval()
    coco_parts_evaluator = coco_eval.CocoEvaluator(coco_parts_val_dataset, ["bbox", "segm"])

    with torch.no_grad():
        for sample in tqdm(val_dataset_it):
            img = sample["image"].to(device)
            img_names = sample["im_name"]
            parts_instances = sample["parts_instances"].squeeze(1).to(device)
            parts_labels = sample["parts_labels"].squeeze(1).to(device)
            fg_mask = sample.get("fg_mask")
            if fg_mask is not None:
                fg_mask = fg_mask.to(device)
                if fg_mask.dim() == 4:
                    fg_mask = fg_mask.squeeze(1)

            outputs = model(img)
            loss_spatial = criterion(
                outputs,
                parts_instances,
                parts_labels,
                w_inst=(0 if train_phase == "phase2_seed" else args["loss_w"]["w_inst"]),
                w_var=(0 if train_phase == "phase2_seed" else args["loss_w"]["w_var"]),
                w_seed=(0 if train_phase == "phase1_gaussian" else args["loss_w"]["w_seed"]),
                w_offset=(0 if train_phase == "phase2_seed" else args["loss_w"]["w_offset"]),
                iou=True,
                iou_meter_parts=iou_meter_parts,
            )
            loss_spatial = loss_spatial.mean()
            loss = loss_spatial

            use_metric = (
                metric_disc_criterion is not None
                or metric_con_criterion is not None
                or metric_triplet_criterion is not None
            ) and emb_dim > 0
            if use_metric:
                loss_disc, loss_con, loss_tri = compute_metric_losses(
                    metric_disc_criterion,
                    metric_con_criterion,
                    metric_triplet_criterion,
                    outputs,
                    parts_instances,
                    fg_mask,
                    n_sigma,
                    n_seed,
                    emb_dim,
                    max_instances=max_instances,
                    max_points_per_image=max_points,
                    background_ratio=background_ratio,
                )
                if metric_disc_criterion is not None and w_metric > 0:
                    loss = loss + w_metric * loss_disc
                loss_disc_meter.update(loss_disc.item())
                loss_con_meter.update(loss_con.item())
                loss_tri_meter.update(loss_tri.item())
            else:
                loss_disc_meter.update(0.0)
                loss_con_meter.update(0.0)
                loss_tri_meter.update(0.0)

            loss_spatial_meter.update(loss_spatial.item())
            loss_meter.update(loss.item())

            # 中文注释：SBD 统计不受“是否保存预测”影响，始终计算并打印
            batch_size = img.shape[0]
            for j in range(batch_size):
                im_filename, _ = os.path.basename(sample["im_name"][j]).split(".")
                im_predictions = outputs[j].detach().cpu().numpy()

                try:
                    results = cluster.cluster(im_predictions)
                    pred_part_map = cluster.draw_part_map(results, cls_idx="0")
                    gt_part_map = parts_instances[j].detach().cpu().numpy().astype(np.int32)
                    lsc_metrics = compute_lsc_metrics(pred_part_map, gt_part_map, filename=im_filename)
                    lsc_per_image.append(lsc_metrics)
                    sbd_meter.update(float(lsc_metrics.SymBestDice))  # 中文注释：每张图都统计 SBD，避免未保存时变成 0
                except Exception as exc:
                    print(f"=> warning: failed to compute phenotyping metrics for {im_filename}: {exc}")

            # 仅在 report_epoch / only_eval / save_tag 时落盘预测与跑 COCO/LSC
            save_outputs = (
                ((epoch % args["report_epoch"] == 0) and (epoch > 0))
                or only_eval
                or (save_tag is not None)
            )
            if not save_outputs:
                continue

            dir_tag = save_tag if save_tag is not None else "{:04d}".format(epoch)
            path_to_dir = os.path.join(args["log_dir"], "reports", "val", dir_tag)
            if overwrite and (not cleared_output_dir) and os.path.isdir(path_to_dir):
                shutil.rmtree(path_to_dir)
                cleared_output_dir = True
            elif overwrite and (not cleared_output_dir):
                cleared_output_dir = True
            os.makedirs(path_to_dir, exist_ok=True)

            for j in range(batch_size):
                im_filename, _ = os.path.basename(sample["im_name"][j]).split(".")
                im_id = os.path.basename(img_names[j])

                im_predictions = outputs[j].detach().cpu().numpy()

                # [METRIC-PHASE1] best_iou 只保存权重，不再写对应的 pred 文件
                if dir_tag != "best":
                    im_predictions.tofile(os.path.join(path_to_dir, im_filename + ".pred"))

                # [METRIC-PHASE1] .pred 含 6+E 通道；cluster 内部仍只用前 6 通道做 Gaussian 聚类
                results = cluster.cluster(im_predictions)
                part_results = cluster.convert_results_to_coco(results)

                coco_parts_evaluator.update({im_id: part_results})

                # .meta：通道数、高宽、dtype，供离线 report 脚本读取 .pred
                with open(os.path.join(path_to_dir, im_filename + ".meta"), "w") as ostream:
                    channels = im_predictions.shape[0]
                    im_height = im_predictions.shape[1]
                    im_width = im_predictions.shape[2]
                    dtype = im_predictions.dtype
                    ostream.write("{:d}\n{:d}\n{:d}\n{}".format(channels, im_height, im_width, dtype))

    # 汇总 COCO AP 与表型 CSV（与上面 save_outputs 条件一致）
    save_outputs = (
        ((epoch % args["report_epoch"] == 0) and (epoch > 0))
        or only_eval
        or (save_tag is not None)
    )
    if save_outputs:
        coco_parts_evaluator.synchronize_between_processes()
        coco_parts_evaluator.accumulate()
        print("=> Part metrics")
        coco_parts_evaluator.summarize()

        try:
            dir_tag = save_tag if save_tag is not None else "{:04d}".format(epoch)
            path_to_dir = os.path.join(args["log_dir"], "reports", "val", dir_tag)

            part_table = extract_coco_table(coco_parts_evaluator, iou_type="segm")
            with open(os.path.join(path_to_dir, "table1_coco_parts.json"), "w", encoding="utf-8") as f:
                json.dump({"parts": part_table}, f, ensure_ascii=False, indent=2)

            lsc_summary = summarize_lsc_metrics(lsc_per_image)
            write_table2_csv(os.path.join(path_to_dir, "table2_phenotyping.csv"), lsc_per_image, lsc_summary)
        except Exception as exc:
            print(f"=> warning: failed to save metrics tables: {exc}")

    val_info["loss"] = loss_meter.avg
    val_info["loss/spatial"] = loss_spatial_meter.avg
    val_info["loss/disc"] = loss_disc_meter.avg
    val_info["loss/con"] = loss_con_meter.avg
    val_info["loss/tri"] = loss_tri_meter.avg
    val_info["iou/part_iou"] = iou_meter_parts.avg
    val_info["sbd"] = sbd_meter.avg  # 中文注释：把验证集平均 SBD 写回全局变量，供 main() 打印和选 best_sbd


def save_checkpoint(state, epoch: int, is_best=False, name="checkpoint"):
    """保存完整恢复状态：固定best + 固定last + 有限数量周期检查点。

    不再创建每次刷新的best_XXXX及其副本；模型、Adam、调度器和epoch均保留。
    """
    print("=> saving checkpoint")
    save_selected_checkpoint(
        state,args["save_dir"],epoch,is_best=is_best,name=name,
        periodic_keep=int(args.get("checkpoint_opts",{}).get("periodic_keep",1)),
    )


if __name__ == "__main__":
    # Windows 下多进程 DataLoader 需要 freeze_support
    from multiprocessing import freeze_support

    freeze_support()
    train_config.configure()
    main()
