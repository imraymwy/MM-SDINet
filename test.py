from pathlib import Path
import argparse
import os
import warnings

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Test DroneVehicle model on the test split.")
    parser.add_argument(
        "--weights",
        default=ROOT / "checkpoints" / "DroneVehicle-best.pt",
        type=Path,
        help="Path to the trained model weights.",
    )
    parser.add_argument(
        "--data",
        default=ROOT / "ultralytics" / "cfg" / "datasets" / "DroneVehicle.yaml",
        type=Path,
        help="Path to the dataset yaml.",
    )
    parser.add_argument("--name", default=ROOT / "run" / "test" / "exp", type=Path, help="Result save name/path.")
    parser.add_argument("--imgsz", default=640, type=int, help="Inference image size.")
    parser.add_argument("--batch", default=1, type=int, help="Test batch size. Use 1 to measure true per-image dynamic early-exit latency.")
    parser.add_argument("--device", default=None, help="CUDA device, e.g. 0 or 0,1. Uses Ultralytics default if unset.")
    parser.add_argument("--conf", default=None, type=float, help="Confidence threshold.")
    parser.add_argument("--iou", default=0.6, type=float, help="IoU threshold for NMS.")
    parser.add_argument("--save-json", action="store_true", help="Save COCO-format JSON results.")
    parser.add_argument("--save-txt", action="store_true", help="Save predictions as label txt files.")
    parser.add_argument("--save-conf", action="store_true", help="Save confidence scores in txt labels.")
    return parser.parse_args()


def main():
    torch.use_deterministic_algorithms(False)
    warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")
    os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

    args = parse_args()
    model = YOLO(str(args.weights))

    val_kwargs = {
        "data": str(args.data),
        "split": "test",
        "name": str(args.name),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "iou": args.iou,
        "save_json": args.save_json,
        "save_txt": args.save_txt,
        "save_conf": args.save_conf,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device
    if args.conf is not None:
        val_kwargs["conf"] = args.conf

    model.val(**val_kwargs)


if __name__ == "__main__":
    main()
