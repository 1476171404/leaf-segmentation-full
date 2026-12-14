"""Gaussian clustering settings used for validation."""

import train_config


def get_args():
    options, size, *_ = train_config.CONFIG
    root = options.data.resolve()
    return dict(
        train_img_dir=str(root / "images" / "train"),
        val_img_dir=str(root / "images" / "val"),
        val_anno_dir=str(root / "annos" / "val"),
        test_img_dir=str(root / "images" / "test"),
        report_dir=str(options.output.resolve() / "logs" / "reports"),
        width=size, height=size, n_classes=1, n_sigma=3, apply_offsets=True,
        nms_kernel=9, prob_thres=0.4, sigma_scale=10.0, alpha_scale=11.0,
        parts_area_thres=32, parts_score_thres=0.8, cls_colors={"0": "#ff0000"},
    )
