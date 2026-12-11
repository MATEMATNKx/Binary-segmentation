from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .data import image_tensor
from .model import UNet
from .runtime import device_for, make_run, read_checkpoint, unique_name, write_json


def load_model(checkpoint_path, device):
    checkpoint = read_checkpoint(checkpoint_path)
    torch.set_num_threads(checkpoint["config"]["training"]["cpu_threads"])
    model = UNet(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint


def predict(checkpoint_path, inputs, output=None, device="cpu", threshold=None):
    device = device_for(device)
    model, checkpoint = load_model(checkpoint_path, device)
    config = checkpoint["config"]
    threshold = config["training"]["threshold"] if threshold is None else threshold
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie between 0 and 1")
    files = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    if not files:
        raise ValueError("No input images")
    run = make_run(output or Path(config["output"]["root"]) / "predictions", "predict")
    results = []
    with torch.inference_mode():
        for path in files:
            with Image.open(path) as source:
                original_size = source.size
                x = image_tensor(source, config["data"]["input_size"]).unsqueeze(0).to(device)
            probabilities = model(x).float().sigmoid()
            probabilities = F.interpolate(probabilities, size=(original_size[1], original_size[0]),
                                          mode="bilinear", align_corners=False)
            mask = (probabilities[0, 0].cpu().numpy() >= threshold).astype(np.uint8) * 255
            destination = run / (unique_name(path.stem + "_mask") + ".png")
            Image.fromarray(mask).save(destination)
            results.append({"input": str(path.resolve()), "mask": str(destination.resolve())})
    write_json(run / "predictions.json", {"checkpoint": str(Path(checkpoint_path).resolve()),
                                          "classes": config["data"]["classes"],
                                          "threshold": threshold, "files": results})
    print(f"Predictions: {run}", flush=True)
    return run


def export_onnx(checkpoint_path, output=None):
    import onnx
    import onnxruntime as ort

    model, checkpoint = load_model(checkpoint_path, torch.device("cpu"))
    config = checkpoint["config"]
    size = config["data"]["input_size"]
    run = make_run(output or Path(config["output"]["root"]) / "exports", "onnx")
    path = run / (unique_name("unet_logits") + ".onnx")
    sample = torch.rand(1, 3, *size, generator=torch.Generator().manual_seed(123))
    with torch.inference_mode():
        torch.onnx.export(model, sample, str(path), input_names=["images"], output_names=["logits"],
                          opset_version=17, dynamo=False,
                          dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}})
    graph = onnx.load(str(path))
    onnx.helper.set_model_props(graph, {"classes": ",".join(config["data"]["classes"]),
                                      "input": "float32 NCHW RGB [0,1] resized bilinearly",
                                      "output": "foreground logits; apply sigmoid then threshold"})
    onnx.save(graph, str(path))
    onnx.checker.check_model(graph, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = config["training"]["cpu_threads"]
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    errors = []
    for batch in (1, 2):
        value = torch.rand(batch, 3, *size, generator=torch.Generator().manual_seed(123 + batch))
        with torch.inference_mode():
            expected = model(value).numpy()
        actual = session.run(["logits"], {"images": value.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
        errors.append({"batch": batch, "max_abs_error": float(np.max(np.abs(actual - expected)))})
    write_json(run / "verification.json", {"checkpoint": str(Path(checkpoint_path).resolve()),
                                           "onnx": str(path.resolve()), "checker": "passed",
                                           "comparisons": errors, "input": ["N", 3, *size],
                                           "output": ["N", 1, *size], "output_kind": "logits",
                                           "classes": config["data"]["classes"],
                                           "rtol": 1e-3, "atol": 1e-4})
    print(f"Verified ONNX: {path}\nComparisons: {errors}", flush=True)
    return path
