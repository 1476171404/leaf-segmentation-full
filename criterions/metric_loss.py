import torch
from .discriminative import DiscriminativeLoss
from .metric_adapter import instances_to_masks, prepare_metric_batch, split_prediction_channels, metric_emb_to_pixels

def build_discriminative_criterion(opts):
    return DiscriminativeLoss(delta_d=float(opts.get("delta_d",1.5)), delta_v=float(opts.get("delta_v",.5)), alpha=float(opts.get("alpha",.5)), beta=float(opts.get("beta",.1)), w_v=float(opts.get("w_v",.1)), w_d=float(opts.get("w_d",1.0)), margin=float(opts.get("margin",.2)), reduction=opts.get("reduction","mean"))

def build_metric_criteria(opts, enable_disc=True, **_):
    return (build_discriminative_criterion(opts) if enable_disc else None), None, None

def compute_metric_losses(disc_criterion, _unused_con, _unused_triplet, outputs, parts_instances, fg_mask, n_sigma, n_seed_classes, embedding_dim, max_instances=24, max_points_per_image=6144, background_ratio=.5):
    batch = prepare_metric_batch(outputs, parts_instances, fg_mask=fg_mask, n_sigma=n_sigma, n_seed_classes=n_seed_classes, embedding_dim=embedding_dim, max_instances=max_instances, max_points_per_image=max_points_per_image, compute_boundary=False, background_ratio=background_ratio)
    zero = batch["ref"].new_tensor(0.)
    if not batch["valid"] or disc_criterion is None: return zero, zero, zero
    _, _, _, metric_map = split_prediction_channels(outputs, n_sigma, n_seed_classes, embedding_dim)
    embedded = metric_emb_to_pixels(metric_map)
    if fg_mask is None: fg_mask = parts_instances > 0
    masks, size, _ = instances_to_masks(parts_instances, max_instances=max_instances)
    loss = disc_criterion(embedded, masks, size, fg_mask.reshape(fg_mask.size(0), -1).bool())
    return loss, zero, zero
