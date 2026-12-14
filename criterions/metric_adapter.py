# =============================================================================
# metric 数据适配层
#
# 作用：把 BranchedERFNet 拼接输出 + GT 前景/实例图，转成 metric 损失需要的
#       (embedded, masks, size, fg_mask) 数据。
# =============================================================================

import torch
import torch.nn.functional as F


def split_prediction_channels(prediction, n_sigma, n_seed_classes, embedding_dim):
    start_seed = 2 + n_sigma
    end_seed = start_seed + n_seed_classes
    end_metric = end_seed + embedding_dim

    geometry = prediction[:, 0:2]
    sigma = prediction[:, 2:start_seed]
    seed = prediction[:, start_seed:end_seed]
    metric = prediction[:, end_seed:end_metric] if embedding_dim > 0 else None

    return geometry, sigma, seed, metric


def metric_emb_to_pixels(metric_emb, normalize=True):
    batch_size, emb_dim, height, width = metric_emb.shape
    flat = metric_emb.permute(0, 2, 3, 1).reshape(batch_size, height * width, emb_dim)
    if normalize:
        flat = F.normalize(flat, p=2, dim=2)
    return flat


def instances_to_masks(parts_instances, max_instances=24):
    if parts_instances.dim() == 4:
        parts_instances = parts_instances.squeeze(1)

    batch_size, height, width = parts_instances.shape
    num_pixels = height * width
    flat = parts_instances.reshape(batch_size, num_pixels).long()
    device = flat.device

    masks = torch.zeros(batch_size, num_pixels, max_instances, dtype=torch.float32, device=device)
    fg_mask = torch.zeros(batch_size, num_pixels, dtype=torch.bool, device=device)
    sizes = []

    for b in range(batch_size):
        inst_ids = torch.unique(flat[b])
        inst_ids = inst_ids[inst_ids != 0]
        n_inst = int(inst_ids.numel())
        n_use = min(n_inst, max_instances)
        sizes.append(n_use)
        for k in range(n_use):
            cur = flat[b] == inst_ids[k]
            masks[b, :, k] = cur.float()
            fg_mask[b] |= cur

    size = torch.tensor(sizes, device=device, dtype=torch.long)
    return masks, size, fg_mask


def _boundary_flags_flat(inst_masks, height, width):
    device = inst_masks.device
    num_pixels = inst_masks.size(0)
    boundary = torch.zeros(num_pixels, dtype=torch.bool, device=device)
    n_inst = inst_masks.size(1)

    for k in range(n_inst):
        fg = inst_masks[:, k].view(height, width) > 0
        if not bool(fg.any()):
            continue
        up = torch.zeros_like(fg)
        down = torch.zeros_like(fg)
        left = torch.zeros_like(fg)
        right = torch.zeros_like(fg)
        up[1:, :] = fg[:-1, :]
        down[:-1, :] = fg[1:, :]
        left[:, 1:] = fg[:, :-1]
        right[:, :-1] = fg[:, 1:]
        interior = fg & up & down & left & right
        boundary |= (fg & ~interior).reshape(-1)

    return boundary


def subsample_foreground_pixels(
    embedded,
    masks,
    size,
    fg_mask,
    height,
    width,
    max_points_per_image,
    compute_boundary=False,
    background_ratio=0.5,
):
    batch_size = embedded.size(0)
    out_emb, out_masks, out_fg_mask, out_boundary, new_sizes = [], [], [], [], []
    fg_mask = fg_mask.reshape(fg_mask.size(0), -1).bool()

    if max_points_per_image is None or int(max_points_per_image) <= 0:
        max_points_per_image = None
    else:
        max_points_per_image = int(max_points_per_image)

    for b in range(batch_size):
        n_inst = int(size[b].item())
        if n_inst == 0:
            out_emb.append(embedded.new_zeros(0, embedded.size(2)))
            out_masks.append(masks.new_zeros(0, masks.size(2)))
            out_fg_mask.append(embedded.new_zeros(0, dtype=torch.bool))
            out_boundary.append(embedded.new_zeros(0, dtype=torch.bool))
            new_sizes.append(0)
            continue

        inst_masks = masks[b, :, :n_inst]
        fg = fg_mask[b]
        fg_idx = torch.nonzero(fg, as_tuple=False).squeeze(1)
        bg_idx = torch.nonzero(~fg, as_tuple=False).squeeze(1)

        boundary_full = _boundary_flags_flat(inst_masks, height, width) if compute_boundary else None

        if max_points_per_image is None:
            fg_quota = fg_idx.numel()
            bg_quota = bg_idx.numel()
        else:
            total_quota = max_points_per_image
            bg_quota = min(bg_idx.numel(), int(round(total_quota * float(background_ratio))))
            fg_quota = min(fg_idx.numel(), total_quota - bg_quota)
            remaining = total_quota - fg_quota - bg_quota
            extra_fg = min(fg_idx.numel() - fg_quota, remaining)
            fg_quota += max(extra_fg, 0)
            remaining = total_quota - fg_quota - bg_quota
            bg_quota += min(bg_idx.numel() - bg_quota, max(remaining, 0))

        if fg_quota < fg_idx.numel():
            fg_idx = fg_idx[torch.randperm(fg_idx.numel(), device=fg_idx.device)[:fg_quota]]
        if bg_quota < bg_idx.numel():
            bg_idx = bg_idx[torch.randperm(bg_idx.numel(), device=bg_idx.device)[:bg_quota]]

        idx = torch.cat([fg_idx, bg_idx], dim=0)
        if idx.numel() > 1:
            idx = idx[torch.randperm(idx.numel(), device=idx.device)]

        out_emb.append(embedded[b, idx])
        out_masks.append(masks[b, idx])
        out_fg_mask.append(fg[idx])
        out_boundary.append(boundary_full[idx] if boundary_full is not None else None)
        new_sizes.append(n_inst)

    new_size = torch.tensor(new_sizes, device=embedded.device, dtype=torch.long)
    return out_emb, out_masks, out_fg_mask, new_size, out_boundary


def prepare_metric_batch(
    outputs,
    parts_instances,
    fg_mask=None,
    n_sigma=None,
    n_seed_classes=None,
    embedding_dim=0,
    max_instances=24,
    max_points_per_image=6144,
    compute_boundary=False,
    background_ratio=0.5,
):
    ref = outputs
    empty = {
        "valid": False,
        "ref": ref,
        "emb_list": [],
        "mask_list": [],
        "fg_list": [],
        "boundary_list": [],
        "size": ref.new_zeros(0, dtype=torch.long),
    }

    if n_sigma is None or n_seed_classes is None:
        raise ValueError("n_sigma and n_seed_classes must be provided")

    _, _, _, metric_map = split_prediction_channels(outputs, n_sigma, n_seed_classes, embedding_dim)
    if metric_map is None or embedding_dim <= 0:
        return empty

    _, _, height, width = metric_map.shape
    embedded = metric_emb_to_pixels(metric_map)
    masks, size, fg_from_instances = instances_to_masks(parts_instances, max_instances=max_instances)
    if fg_mask is None:
        fg_mask = fg_from_instances
    else:
        if fg_mask.dim() == 4:
            fg_mask = fg_mask.squeeze(1)
        fg_mask = fg_mask.reshape(fg_mask.size(0), -1).bool()

    if int(size.max().item()) == 0:
        return empty

    emb_list, mask_list, fg_list, size, boundary_list = subsample_foreground_pixels(
        embedded,
        masks,
        size,
        fg_mask,
        height,
        width,
        max_points_per_image,
        compute_boundary=compute_boundary,
        background_ratio=background_ratio,
    )

    return {
        "valid": True,
        "ref": ref,
        "emb_list": emb_list,
        "mask_list": mask_list,
        "fg_list": fg_list,
        "boundary_list": boundary_list,
        "size": size,
    }
