import json
import math
import os
from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import assert_resume_compatible, validate
from .data import CocoBinaryDataset
from .model import UNet
from .runtime import (device_for, make_run, read_checkpoint, restore_rng, rng_state,
                      seed_everything, unique_name, write_json)
from .visuals import preview_indices, save_epoch_visuals


def segmentation_loss(logits, targets, bce_weight=1.0, dice_weight=1.0):
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probabilities = logits.sigmoid()
    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    denominator = probabilities.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = 1 - ((2 * intersection + 1) / (denominator + 1)).mean()
    return bce_weight * bce + dice_weight * dice


def run_epoch(model, loader, device, cfg, optimizer=None, scaler=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    total_loss, samples, tp, fp, fn = 0.0, 0, 0, 0, 0
    optimizer_steps, amp_skipped_steps = 0, 0
    limit = min(len(loader), max_batches or len(loader))
    with torch.set_grad_enabled(training):
        progress = tqdm(total=limit, desc="train" if training else "val", leave=False)
        try:
            for step, (images, targets) in enumerate(loader):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=cfg["amp"] and device.type == "cuda"):
                    logits = model(images)
                    loss = segmentation_loss(logits, targets, cfg["bce_weight"], cfg["dice_weight"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss; checkpoint not advanced")
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    # AMP overflow is recoverable: GradScaler skips the update and
                    # reduces its scale. Non-AMP nonfinite gradients are an error.
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"] or math.inf,
                                                   error_if_nonfinite=not scaler.is_enabled())
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < previous_scale:
                        amp_skipped_steps += 1
                    else:
                        optimizer_steps += 1
                with torch.no_grad():
                    predictions = logits.float().sigmoid() >= cfg["threshold"]
                    truth = targets.bool()
                    tp += int((predictions & truth).sum())
                    fp += int((predictions & ~truth).sum())
                    fn += int((~predictions & truth).sum())
                total_loss += loss.item() * images.shape[0]
                samples += images.shape[0]
                progress.update(1)
                if step + 1 >= limit:
                    break
        finally:
            progress.close()
    if not samples:
        raise ValueError("Empty dataset")
    return {"loss": total_loss / samples, "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
            "samples": samples, "tp": tp, "fp": fp, "fn": fn,
            "optimizer_steps": optimizer_steps, "amp_skipped_steps": amp_skipped_steps}


def train(config, resume=None):
    config = validate(deepcopy(config))
    checkpoint = read_checkpoint(resume) if resume else None
    if checkpoint:
        assert_resume_compatible(checkpoint["config"], config)
    t, d = config["training"], config["data"]
    start = checkpoint["epoch"] if checkpoint else 0
    if start >= t["epochs"]:
        raise ValueError(f"Already completed {start} epochs; increase total epochs above {start}")
    device = device_for(t["device"])
    seed_everything(t["seed"], t["deterministic"], t["cpu_threads"])
    datasets = [CocoBinaryDataset(d[f"{split}_images"], d[f"{split}_annotations"],
                                 d["classes"], d["input_size"],
                                 d["horizontal_flip"] if split == "train" else 0, t["seed"])
                for split in ("train", "val")]
    generator = torch.Generator().manual_seed(t["seed"])
    loaders = [DataLoader(ds, batch_size=t["batch_size"], shuffle=index == 0,
                          num_workers=t["num_workers"], pin_memory=device.type == "cuda",
                          generator=generator, persistent_workers=False)
               for index, ds in enumerate(datasets)]
    selected_previews = {split: preview_indices(ds, config["output"]["preview_samples"], t["seed"])
                         for split, ds in zip(("train", "val"), datasets)} if config["output"]["preview_every"] else None
    model = UNet(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=t["scheduler_factor"], patience=t["scheduler_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")
    best_iou, best_checkpoint, history = -1.0, None, []
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler.is_enabled() and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        best_iou, history = checkpoint["best_iou"], checkpoint["history"]
        best_checkpoint = checkpoint["best_checkpoint"]
        restore_rng(checkpoint["rng"], generator)
    run = make_run(config["output"]["root"], "resume" if resume else "train")
    (run / "checkpoints").mkdir()
    with (run / "config.yaml").open("x", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    write_json(run / "run.json", {"parent_checkpoint": str(Path(resume).resolve()) if resume else None,
                                 "device": str(device), "torch": str(torch.__version__),
                                 "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                 "train_images": len(datasets[0]), "val_images": len(datasets[1]),
                                 "debug_subset": bool(t["max_train_batches"] or t["max_val_batches"])})
    if best_checkpoint:
        write_json(run / "best.json", {"checkpoint": best_checkpoint, "iou": best_iou, "inherited": True})
    print(f"Run: {run}\nParameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    if t["max_train_batches"] or t["max_val_batches"]:
        print("WARNING: debug batch limits enabled; metrics are NOT full COCO metrics.", flush=True)
    for epoch in range(start, t["epochs"]):
        datasets[0].epoch = epoch
        train_metrics = run_epoch(model, loaders[0], device, t, optimizer, scaler, t["max_train_batches"])
        val_metrics = run_epoch(model, loaders[1], device, t, max_batches=t["max_val_batches"])
        scheduler.step(val_metrics["iou"])
        improved = val_metrics["iou"] > best_iou
        tags = ["last"]
        if improved:
            best_iou = val_metrics["iou"]
            tags.append("best")
        if (epoch + 1) % config["output"]["save_every"] == 0:
            tags.append("periodic")
        path = run / "checkpoints" / (unique_name(f"epoch_{epoch + 1:04d}_{'_'.join(tags)}") + ".pt")
        if improved:
            best_checkpoint = str(path.resolve())
        metrics = {"epoch": epoch + 1, "train": train_metrics, "val": val_metrics,
                   "lr": optimizer.param_groups[0]["lr"]}
        history.append(metrics)
        state = {"format_version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch + 1,
                 "config": config, "rng": rng_state(generator), "best_iou": best_iou,
                 "best_checkpoint": best_checkpoint, "history": history, "torch_version": str(torch.__version__)}
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)
        write_json(run / "last.json", {"checkpoint": str(path.resolve()), "epoch": epoch + 1})
        if improved:
            write_json(run / "best.json", {"checkpoint": str(path.resolve()), "iou": best_iou})
        write_json(run / "history.json", history)
        print(json.dumps(metrics), flush=True)
        print(f"Checkpoint: {path}", flush=True)
        # Checkpoint is already safe on disk. Keep rendering outside the training RNG stream.
        saved_rng = rng_state(generator)
        try:
            save_epoch_visuals(model, datasets, history, config, run, selected_previews)
        finally:
            restore_rng(saved_rng, generator)
    return run
