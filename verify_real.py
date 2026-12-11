"""Short, bounded verification against the real datasets configured in YAML."""
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from coco_seg.config import load_config
from coco_seg.data import CocoBinaryDataset
from coco_seg.inference import export_onnx, predict
from coco_seg.runtime import make_run, read_checkpoint, write_json
from coco_seg.train import train


def main():
    root = Path(__file__).resolve().parent
    config = load_config(root / "configs" / "coco.yaml")
    report_dir = make_run(Path(config["output"]["root"]) / "verification", "real_coco")
    config["output"]["root"] = str(report_dir)
    config["training"].update(epochs=1, max_train_batches=2, max_val_batches=2)
    report = {"torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0),
              "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
              "config": config}
    d = config["data"]
    ds = CocoBinaryDataset(d["val_images"], d["val_annotations"], d["classes"], d["input_size"])
    actual_files = {entry.name for entry in os.scandir(d["val_images"]) if entry.is_file()}
    assert all(info["file_name"] in actual_files for info in ds.coco.imgs.values())
    positive = next(i for i in ds.ids if ds.annotations[i])
    negative = next(i for i in ds.ids if not ds.annotations[i])
    crowd = next(i for i in ds.ids if any(a.get("iscrowd") for a in ds.annotations[i]))
    for image_id in (positive, negative, crowd):
        image, mask = ds[ds.ids.index(image_id)]
        assert image.shape == (3, *d["input_size"])
        assert mask.shape == (1, *d["input_size"])
        assert set(mask.unique().tolist()) <= {0., 1.}
        if image_id == negative:
            assert mask.sum() == 0
        else:
            assert mask.sum() > 0
    union = CocoBinaryDataset(d["val_images"], d["val_annotations"], ["person", "dog"], d["input_size"])
    dog_id = next(i for i in union.ids if any(a["category_id"] == 18 for a in union.annotations[i]))
    assert np.all(union.mask(dog_id) >= ds.mask(dog_id))
    report["data_checks"] = {"val_count": len(ds), "negative_count": sum(not ds.annotations[i] for i in ds.ids),
                             "all_val_filenames_present": True,
                             "positive_image_id": positive, "negative_image_id": negative,
                             "crowd_image_id": crowd, "person_dog_union_image_id": dog_id}
    input_files = [str(Path(d["val_images"]) / ds.coco.imgs[i]["file_name"]) for i in (positive, negative)]
    del ds, union
    torch.cuda.reset_peak_memory_stats()
    first = train(config)
    checkpoint = json.loads((first / "last.json").read_text())["checkpoint"]
    first_state = read_checkpoint(checkpoint)
    assert first_state["optimizer"]["state"]
    assert first_state["scaler"]
    resumed_config = deepcopy(config)
    resumed_config["training"]["epochs"] = 2
    resumed = train(resumed_config, checkpoint)
    final_checkpoint = json.loads((resumed / "last.json").read_text())["checkpoint"]
    final_state = read_checkpoint(final_checkpoint)
    assert final_state["epoch"] == 2
    assert any(not torch.equal(v, final_state["model"][k]) for k, v in first_state["model"].items())
    assert Path(checkpoint).exists()
    report["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
    report["peak_cuda_reserved_gib"] = torch.cuda.max_memory_reserved() / 1024**3
    report["first_run"], report["resumed_run"] = str(first), str(resumed)
    report["final_checkpoint"] = final_checkpoint
    report["history"] = final_state["history"]
    del first_state, final_state
    torch.cuda.empty_cache()
    report["onnx"] = str(export_onnx(final_checkpoint))
    prediction_dir = predict(final_checkpoint, input_files, device="cuda")
    predictions = json.loads((prediction_dir / "predictions.json").read_text())["files"]
    for entry in predictions:
        with Image.open(entry["input"]) as original, Image.open(entry["mask"]) as mask:
            assert original.size == mask.size
            assert set(np.unique(np.array(mask))) <= {0, 255}
    report["predictions"] = str(prediction_dir)
    write_json(report_dir / "report.json", report)
    print(f"REAL DATA VERIFICATION PASSED: {report_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
