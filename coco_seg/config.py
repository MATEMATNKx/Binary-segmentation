from copy import deepcopy
from pathlib import Path

import yaml


def validate(config):
    d, m, t, o = (config[k] for k in ("data", "model", "training", "output"))
    # Defaults also apply when resuming older checkpoints without visual settings.
    o.setdefault("save_loss_plot", True)
    o.setdefault("preview_every", 1)
    o.setdefault("preview_samples", 4)
    if not isinstance(o["save_loss_plot"], bool):
        raise ValueError("output.save_loss_plot must be true or false")
    if type(o["preview_every"]) is not int or o["preview_every"] < 0:
        raise ValueError("output.preview_every must be a nonnegative integer")
    if type(o["preview_samples"]) is not int or not 1 <= o["preview_samples"] <= 16:
        raise ValueError("output.preview_samples must be an integer from 1 to 16")
    if not d["classes"] or not all(isinstance(c, str) for c in d["classes"]):
        raise ValueError("data.classes must be a nonempty list of COCO category names")
    if len(set(d["classes"])) != len(d["classes"]):
        raise ValueError("Duplicate class names")
    if len(d["input_size"]) != 2 or any(not isinstance(n, int) or n < 32 or n % 16 for n in d["input_size"]):
        raise ValueError("input_size must contain height/width >=32, divisible by 16")
    if m["base_channels"] < 8 or m["base_channels"] % 8:
        raise ValueError("base_channels must be a positive multiple of 8")
    if not 0 <= d["horizontal_flip"] <= 1 or not 0 < t["threshold"] < 1:
        raise ValueError("Invalid augmentation probability or threshold")
    if min(t["batch_size"], t["epochs"], t["cpu_threads"], o["save_every"]) < 1 or t["num_workers"] < 0:
        raise ValueError("Invalid batch/epoch/worker/save configuration")
    if t["lr"] <= 0 or t["weight_decay"] < 0 or t["gradient_clip"] < 0:
        raise ValueError("Invalid optimizer parameters")
    if min(t["bce_weight"], t["dice_weight"]) < 0 or t["bce_weight"] + t["dice_weight"] <= 0:
        raise ValueError("Loss weights must be nonnegative and not both zero")
    if not 0 < t["scheduler_factor"] < 1 or t["scheduler_patience"] < 0:
        raise ValueError("Invalid scheduler configuration")
    for k in ("max_train_batches", "max_val_batches"):
        if t[k] is not None and (not isinstance(t[k], int) or t[k] < 1):
            raise ValueError(f"{k} must be null or a positive integer")
    return config


def load_config(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for key in ("train_images", "val_images", "train_annotations", "val_annotations"):
        value = Path(config["data"][key]).expanduser()
        config["data"][key] = str((path.parent / value).resolve())
    config["output"]["root"] = str((path.parent / Path(config["output"]["root"]).expanduser()).resolve())
    return validate(config)


def assert_resume_compatible(old, new):
    old, new = deepcopy(old), deepcopy(new)
    # Epoch budget may increase, runtime placement/output location may change.
    for cfg in (old, new):
        cfg.pop("output")
        for key in ("epochs", "device", "num_workers", "cpu_threads"):
            cfg["training"].pop(key)
        cfg["data"]["classes"] = sorted(cfg["data"]["classes"])
    if old != new:
        raise ValueError("Resume requires identical model, data/classes, preprocessing and training settings. "
                         "Start a NEW run to change them; only epochs/device/workers/threads/output may change.")
