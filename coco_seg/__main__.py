import argparse
from copy import deepcopy
from pathlib import Path

from .config import load_config
from .inference import export_onnx, predict
from .runtime import read_checkpoint
from .train import train


def main():
    parser = argparse.ArgumentParser(description="COCO binary semantic segmentation (union of selected classes)")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train")
    p.add_argument("--config", help="YAML; on resume default is the saved checkpoint configuration")
    p.add_argument("--resume", help="Trusted full checkpoint .pt")
    p.add_argument("--epochs", type=int, help="Total epochs, including already completed epochs")
    p.add_argument("--max-train-batches", type=int, help="Debug limit, persisted in checkpoint")
    p.add_argument("--max-val-batches", type=int, help="Debug limit, persisted in checkpoint")
    p = commands.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", help="Output directory; a unique subfolder is always created")
    p = commands.add_parser("predict")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", nargs="+", required=True, help="Image paths and/or directories (nonrecursive)")
    p.add_argument("--output")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threshold", type=float)
    p = commands.add_parser("visualize", help="Save loss plot and train/val collages from a checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output")
    p.add_argument("--device", default="cpu")
    p.add_argument("--samples", type=int, help="Examples per split (1 to 16)")
    args = parser.parse_args()
    if args.command == "train":
        if args.config:
            config = load_config(args.config)
        elif args.resume:
            config = deepcopy(read_checkpoint(args.resume)["config"])
        else:
            config = load_config(Path(__file__).resolve().parents[1] / "configs" / "coco.yaml")
        for option in ("epochs", "max_train_batches", "max_val_batches"):
            value = getattr(args, option)
            if value is not None:
                config["training"][option] = value
        train(config, args.resume)
    elif args.command == "export":
        export_onnx(args.checkpoint, args.output)
    elif args.command == "predict":
        predict(args.checkpoint, args.input, args.output, args.device, args.threshold)
    elif args.command == "visualize":
        from .visuals import visualize_checkpoint
        visualize_checkpoint(args.checkpoint, args.output, args.device, args.samples)


if __name__ == "__main__":
    main()
