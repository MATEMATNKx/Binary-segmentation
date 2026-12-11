"""Headless PNG reports. Rendering does not update model weights or training RNG."""
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .runtime import make_run, unique_name, write_json


def figure(width, height):
    # Direct Agg canvas: works in terminals, workers and machines without a GUI.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def save_loss_plot(history, folder, debug=False):
    from matplotlib.ticker import MaxNLocator
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    epochs = [entry["epoch"] for entry in history]
    fig = figure(9, 4.8)
    ax = fig.subplots()
    for split, color in (("train", "#2563eb"), ("val", "#ea580c")):
        ax.plot(epochs, [entry[split]["loss"] for entry in history],
                label=split, color=color, marker="o", markersize=4, linewidth=2)
    ax.set(title="Loss: train / val" + (" — отладочная подвыборка" if debug else ""),
           xlabel="Эпоха", ylabel="BCE + Dice (с весами из YAML)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    path = folder / (unique_name(f"loss_epoch_{epochs[-1]:04d}") + ".png")
    try:
        fig.savefig(path, dpi=150)
    finally:
        fig.clear()
    return path


def preview_indices(dataset, count, seed):
    """Fixed local RNG; prefer positives plus one negative, never duplicate IDs."""
    positives, negatives = [], []
    for index, image_id in enumerate(dataset.ids):
        (positives if dataset.annotations[image_id] else negatives).append(index)
    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    count = min(count, len(dataset))
    positive_count = min(len(positives), count - int(bool(negatives) and count > 1))
    selected = positives[:positive_count]
    selected.extend(negatives[:count - len(selected)])
    selected.extend(positives[positive_count:positive_count + count - len(selected)])
    return selected


def save_collage(model, dataset, indices, device, threshold, amp, epoch, split, folder, classes, debug=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure(12, 3 * len(indices) + 0.8)
    axes = fig.subplots(len(indices), 4, squeeze=False)
    titles = ("Изображение", "Правильная маска", "Предсказание", "Предсказание поверх фото")
    rows = []
    previous_mode = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for row, index in enumerate(indices):
                image, target = dataset.get_sample(index, augment=False)
                # One example at a time: preview memory is independent of sample count.
                with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                    logits = model(image.unsqueeze(0).to(device))
                probability = logits[0, 0].float().sigmoid().cpu().numpy()
                prediction = probability >= threshold
                rgb = image.permute(1, 2, 0).numpy()
                truth = target[0].numpy()
                overlay = rgb.copy()
                overlay[prediction] = 0.55 * rgb[prediction] + 0.45 * np.array([0.1, 0.9, 0.35])
                image_id = dataset.ids[index]
                info = dataset.coco.imgs[image_id]
                for col, value in enumerate((rgb, truth, prediction, overlay)):
                    ax = axes[row, col]
                    ax.imshow(value, cmap="gray" if col in (1, 2) else None,
                              vmin=0, vmax=1, interpolation="nearest")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.spines[:].set_visible(False)
                    if row == 0:
                        ax.set_title(titles[col], fontsize=11, pad=12)
                axes[row, 0].set_ylabel(f"ID {image_id}\n" + ("foreground" if truth.any() else "фон"), fontsize=10)
                rows.append({"image_id": image_id, "file_name": info["file_name"],
                             "target_pixels": int(truth.sum()), "predicted_pixels": int(prediction.sum())})
        description = f"{split.upper()} | эпоха {epoch} | {', '.join(classes)} | порог {threshold:g}"
        if debug:
            description += "\nПробный запуск — качество модели не оценено"
        fig.suptitle(description, fontsize=14)
        path = folder / (unique_name(f"{split}_epoch_{epoch:04d}") + ".png")
        fig.savefig(path, dpi=120)
    finally:
        model.train(previous_mode)
        fig.clear()
    return {"image": str(path.resolve()), "examples": rows}


def save_epoch_visuals(model, datasets, history, config, run, selected=None, force=False):
    """Save unique PNGs plus a manifest; older images are never overwritten."""
    t, o = config["training"], config["output"]
    epoch = history[-1]["epoch"]
    debug = bool(t["max_train_batches"] or t["max_val_batches"])
    manifest = {"epoch": epoch, "history_epochs": [h["epoch"] for h in history],
                "threshold": t["threshold"], "debug_subset": debug, "collages": {}}
    if o["save_loss_plot"] or force:
        manifest["loss_plot"] = str(save_loss_plot(history, Path(run) / "plots", debug).resolve())
    if force or (o["preview_every"] and epoch % o["preview_every"] == 0):
        device = next(model.parameters()).device
        for split, dataset in zip(("train", "val"), datasets):
            indices = selected[split] if selected else preview_indices(dataset, o["preview_samples"], t["seed"])
            manifest["collages"][split] = save_collage(
                model, dataset, indices, device, t["threshold"], t["amp"], epoch,
                split, Path(run) / "previews", config["data"]["classes"], debug)
    if "loss_plot" in manifest or manifest["collages"]:
        manifests = Path(run) / "visuals"
        manifests.mkdir(parents=True, exist_ok=True)
        write_json(manifests / (unique_name(f"epoch_{epoch:04d}") + ".json"), manifest)
        write_json(Path(run) / "visuals.json", manifest)
    return manifest


def visualize_checkpoint(checkpoint_path, output=None, device="cpu", samples=None):
    from .config import validate
    from .data import CocoBinaryDataset
    from .inference import load_model
    from .runtime import device_for
    model, checkpoint = load_model(checkpoint_path, device_for(device))
    config = deepcopy(checkpoint["config"])
    if samples is not None:
        config["output"]["preview_samples"] = samples
    validate(config)
    d = config["data"]
    datasets = [CocoBinaryDataset(d[f"{split}_images"], d[f"{split}_annotations"],
                                 d["classes"], d["input_size"]) for split in ("train", "val")]
    run = make_run(output or Path(config["output"]["root"]) / "visualizations", "visualize")
    save_epoch_visuals(model, datasets, checkpoint["history"], config, run, force=True)
    write_json(run / "source.json", {"checkpoint": str(Path(checkpoint_path).resolve())})
    print(f"Visualizations: {run}", flush=True)
    return run
