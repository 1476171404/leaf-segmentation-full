"""Spatial embedding loss for the parts-only instance segmentation model."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from criterions.lovasz_losses import lovasz_hinge


def gaussian(embeddings, center, p_xx, p_yy, p_yx):
    delta = embeddings - center
    exponent = (
        delta[0] * p_xx * delta[0]
        + delta[1] * p_yx * delta[0]
        + delta[0] * p_yx * delta[1]
        + delta[1] * p_yy * delta[1]
    )
    return torch.exp(-0.5 * exponent).unsqueeze(0)


class SpatialEmbLoss(nn.Module):
    """Train offset, sigma and seed maps for leaf instances.

    The prediction layout is ``[offset(2), sigma(n_sigma), seed(n_classes)]``
    followed by optional metric embedding channels. The optional channels are
    deliberately ignored here and are consumed by ``metric_adapter``.
    """

    def __init__(
        self,
        label_ids,
        im_width,
        im_height,
        class_weights=1,
        to_center=True,
        apply_offsets=True,
        n_sigma=1,
        n_classes=1,
        sigma_scale=5.5,
        alpha_scale=1.0,
    ):
        super().__init__()
        self.label_ids = label_ids
        self.im_width = im_width
        self.im_height = im_height
        self.to_center = to_center
        self.apply_offsets = apply_offsets
        self.n_classes = n_classes
        self.n_sigma = n_sigma
        self.sigma_scale = sigma_scale
        self.alpha_scale = alpha_scale
        self.class_weights = class_weights
        self.bg_instance_id = 0

        x_max = int(round(im_width / im_height))
        xm = torch.linspace(0, x_max, im_width).view(1, 1, -1).expand(1, im_height, im_width)
        ym = torch.linspace(0, 1, im_height).view(1, -1, 1).expand(1, im_height, im_width)
        self.register_buffer("xym", torch.cat((xm, ym), dim=0))

        print(
            "Created parts-only spatial emb loss function with: "
            f"to_center={to_center}, n_sigma={n_sigma}, class_weights={class_weights}"
        )

    def forward(
        self,
        prediction,
        parts_instances,
        parts_labels,
        w_inst=1,
        w_var=10,
        w_seed=1,
        w_offset=0,
        iou=False,
        iou_meter_parts=None,
    ):
        batch_size, _, height, width = prediction.shape
        xym = self.xym[:, :height, :width].contiguous()
        total_loss = prediction.new_tensor(0.0)

        for batch_idx in range(batch_size):
            if self.apply_offsets:
                spatial_emb = xym + torch.tanh(prediction[batch_idx, :2])
            else:
                spatial_emb = xym

            sigma_start = 2
            seed_start = sigma_start + self.n_sigma
            sigma = prediction[batch_idx, sigma_start:seed_start]
            seed_map = torch.sigmoid(
                prediction[batch_idx, seed_start:seed_start + self.n_classes]
            )

            instance_loss = prediction.new_tensor(0.0)
            variance_loss = prediction.new_tensor(0.0)
            seed_loss = prediction.new_tensor(0.0)
            offset_loss = prediction.new_tensor(0.0)
            instance_count = 0
            image_instances = parts_instances[batch_idx]
            image_labels = parts_labels[batch_idx]

            for channel, label_id in enumerate(self.label_ids):
                background = image_labels != label_id
                if background.any():
                    seed_loss = seed_loss + F.mse_loss(
                        seed_map[channel][background],
                        torch.zeros_like(seed_map[channel][background]),
                        reduction="sum",
                    )

            instance_ids = torch.unique(image_instances)
            instance_ids = instance_ids[instance_ids != self.bg_instance_id]

            for instance_id in instance_ids:
                instance_mask = image_instances == instance_id
                if not instance_mask.any():
                    continue

                if self.to_center:
                    center = xym[instance_mask.expand_as(xym)].view(2, -1).mean(1).view(2, 1, 1)
                else:
                    center = (
                        spatial_emb[instance_mask.expand_as(spatial_emb)]
                        .view(2, -1)
                        .mean(1)
                        .view(2, 1, 1)
                    )

                sigma_in = sigma[instance_mask.expand_as(sigma)].view(self.n_sigma, -1)
                sigma_mean = sigma_in.mean(1).view(self.n_sigma, 1, 1)
                variance_loss = variance_loss + torch.mean(
                    torch.sum((sigma_in - sigma_mean.detach()) ** 2, dim=0)
                )

                l_11 = torch.exp(sigma_mean[0] * self.sigma_scale)
                l_22 = l_11 if self.n_sigma < 2 else torch.exp(sigma_mean[1] * self.sigma_scale)
                alpha = (
                    sigma_mean[2] * self.alpha_scale * (math.pi / 2)
                    if self.n_sigma >= 3
                    else torch.zeros_like(l_11)
                )
                p_xx = torch.cos(alpha) ** 2 * l_11 + torch.sin(alpha) ** 2 * l_22
                p_yy = torch.sin(alpha) ** 2 * l_11 + torch.cos(alpha) ** 2 * l_22
                p_yx = -torch.cos(alpha) * torch.sin(alpha) * l_11 + torch.sin(alpha) * torch.cos(alpha) * l_22

                probs = gaussian(spatial_emb, center, p_xx, p_yy, p_yx)
                instance_loss = instance_loss + lovasz_hinge(
                    probs * 2 - 1, instance_mask.unsqueeze(0)
                )

                if iou and iou_meter_parts is not None:
                    iou_meter_parts.update(calculate_iou(probs > 0.5, instance_mask))

                offset = spatial_emb[instance_mask.expand_as(spatial_emb)].view(2, -1) - xym[instance_mask.expand_as(xym)].view(2, -1)
                offset_loss = offset_loss + torch.mean(torch.sum(offset ** 2, dim=0))

                labels = torch.unique(image_labels[instance_mask])
                if labels.numel() != 1:
                    raise ValueError("Each instance must have exactly one semantic label")
                channel = self.label_ids.index(int(labels[-1].item()))
                seed_loss = seed_loss + self.class_weights[channel] * F.mse_loss(
                    seed_map[channel][instance_mask],
                    probs[instance_mask.unsqueeze(0)].detach(),
                    reduction="sum",
                )
                instance_count += 1

            if instance_count > 0:
                instance_loss = instance_loss / instance_count
                variance_loss = variance_loss / instance_count

            seed_loss = seed_loss / (height * width)
            total_loss = total_loss + (
                w_inst * instance_loss
                + w_var * variance_loss
                + w_seed * seed_loss
                + w_offset * offset_loss
            )

        return total_loss / max(batch_size, 1)


def calculate_iou(pred, label):
    intersection = ((label == 1) & (pred == 1)).sum()
    union = ((label == 1) | (pred == 1)).sum()
    if not union:
        return 0.0
    return intersection.item() / union.item()
