"""Full-model command-line configuration."""

import argparse
from pathlib import Path

CONFIG = None
DATASETS = {"cvppp": (512, 90, 3601), "msu": (224, 50, 3512)}


def configure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--checkpoint", type=Path, help="A compatible Full checkpoint")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    if options.batch_size < 1 or options.workers < 0 or (options.epochs is not None and options.epochs < 1):
        parser.error("Batch size and epoch count must be positive and workers must be nonnegative")
    if options.phase == 1 and not options.eval_only and options.batch_size < 2:
        parser.error("Phase 1 requires a batch size of at least two for pooled BatchNorm")
    if (options.phase == 2 or options.eval_only) and options.checkpoint is None:
        parser.error("Phase 2 and evaluation require --checkpoint")
    if not options.data.is_dir():
        parser.error(f"Dataset directory does not exist: {options.data}")
    if options.checkpoint is not None and not options.checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {options.checkpoint}")
    size, phase2_epochs, phase1_seed = DATASETS[options.dataset]
    phase = "phase1_gaussian" if options.phase == 1 else "phase2_seed"
    epochs = options.epochs if options.epochs is not None else (512 if options.phase == 1 else phase2_epochs)
    seed = options.seed if options.seed is not None else (phase1_seed if options.phase == 1 else 3408 if options.dataset == "cvppp" else 3411)
    global CONFIG
    CONFIG = (options, size, phase, epochs, seed)


def get_args():
    from torch import ByteTensor, FloatTensor
    from utils.mytransforms import get_transform

    options, size, phase, epochs, seed = CONFIG
    opts = dict(keys=["image", "parts_instances", "parts_labels", "fg_mask"],
                type=[FloatTensor, ByteTensor, ByteTensor, ByteTensor])
    splits = {
        f"{split}_dataset": dict(
            name=options.dataset,
            kwargs=dict(root_dir=str(options.data.resolve()), type_=split,
                        resize_size=(size, size), transform=get_transform([dict(name="ToTensor", opts=opts)])),
            batch_size=options.batch_size, workers=options.workers,
        )
        for split in ("train", "val")
    }
    phase1_loss = dict(w_inst=1, w_var=10, w_seed=0, w_offset=0, w_metric=0.05)
    phase2_loss = dict(w_inst=0, w_var=0, w_seed=1, w_offset=0, w_metric=0)
    output = options.output.resolve()
    return dict(
        **splits,
        cuda=True, save=True, save_dir=str(output), log_dir=str(output / "logs"),
        resume_path=str(options.checkpoint.resolve()) if options.checkpoint else None,
        only_eval=options.eval_only,
        seed_config=dict(enabled=True, seed=seed, deterministic=True, benchmark=False),
        model=dict(name="branched_erfnet", kwargs=dict(
            num_classes=[5, 1, 16], encoder_type="mamba", mamba_variant="mamba_vision_B",
            direction_fusion="adaptive", local_search=False, enable_directional_scan=True,
        )),
        image=dict(im_width=size, im_height=size),
        metric_embedding_dim=16,
        metric_loss_opts=dict(delta_d=1.5, delta_v=0.5, alpha=0.5, beta=0.1, w_v=0.1,
                              w_d=1.0, margin=0.2, max_instances=24,
                              max_points_per_image=32768, background_ratio=0.5),
        train_phase=phase, lr=0.001, w_decay=0, n_epochs=epochs,
        loss_w=phase1_loss if phase == "phase1_gaussian" else phase2_loss,
        report_epoch=150, best_pred_after_epoch=0, sigma_scale=10.0, alpha_scale=11.0,
        loss_opts=dict(to_center=False, apply_offsets=True, n_sigma=3, class_weights=[10], label_ids=[1]),
        checkpoint_opts=dict(periodic_keep=1),
    )
