from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tifffile
import torch
from torch.nn import functional as F

if __package__:
    from .unet import SmallUNet
else:
    from unet import SmallUNet


def prepare_image(image, size):
    """Apply the same image preprocessing used during training."""

    image = np.asarray(image)

    if image.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 image, got {image.dtype}. "
            "Other intensity formats need an agreed conversion."
        )

    if image.ndim != 2 and not (
        image.ndim == 3 and image.shape[2] == 3
    ):
        raise ValueError(
            f"Expected grayscale or RGB image, got {image.shape}"
        )

    height, width = image.shape[:2]

    if height == 0 or width == 0:
        raise ValueError("Image is empty.")

    grayscale = Image.fromarray(image).convert("L")

    scale = size / max(height, width)
    resized_h = max(1, round(height * scale))
    resized_w = max(1, round(width * scale))

    grayscale = grayscale.resize(
        (resized_w, resized_h),
        Image.Resampling.BILINEAR,
    )

    top = (size - resized_h) // 2
    left = (size - resized_w) // 2

    canvas = np.zeros((size, size), dtype=np.float32)

    canvas[
        top:top + resized_h,
        left:left + resized_w,
    ] = np.asarray(grayscale, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)

    metadata = {
        "original_hw": [height, width],
        "resized_hw": [resized_h, resized_w],
        "padding_top_left": [top, left],
    }

    return tensor, metadata


class AponeurosisPredictor:
    def __init__(self, checkpoint_path, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.checkpoint_path = Path(checkpoint_path)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        self.config = checkpoint["config"]
        self.epoch = checkpoint["epoch"]
        self.size = int(self.config["input_size"])
        self.threshold = float(self.config["threshold"])

        self.model = SmallUNet(
            base_channels=int(self.config["base_channels"])
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image):
        tensor, metadata = prepare_image(image, self.size)

        logits = self.model(tensor.to(self.device))
        probabilities = torch.sigmoid(logits)

        top, left = metadata["padding_top_left"]
        resized_h, resized_w = metadata["resized_hw"]
        height, width = metadata["original_hw"]

        # Remove only the padding added by our preprocessing.
        cropped = probabilities[
            :,
            :,
            top:top + resized_h,
            left:left + resized_w,
        ]

        # Restore probabilities before thresholding.
        restored = F.interpolate(
            cropped,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        probability_map = (
            restored[0, 0].cpu().numpy().astype(np.float32)
        )

        if not np.isfinite(probability_map).all():
            raise RuntimeError("Prediction contains non-finite values.")

        binary_mask = (
            probability_map >= self.threshold
        ).astype(np.uint8)

        return probability_map, binary_mask


def read_image(path):
    path = Path(path)

    if path.suffix.lower() in [".tif", ".tiff"]:
        return tifffile.imread(path)

    with Image.open(path) as image:
        return np.array(image)


def main(args):
    image = read_image(args.image)

    predictor = AponeurosisPredictor(
        args.checkpoint, device=args.device
    )

    probabilities, mask = predictor.predict(image)

    assert probabilities.shape == image.shape[:2]
    assert mask.shape == image.shape[:2]
    assert probabilities.min() >= 0
    assert probabilities.max() <= 1
    assert np.isin(mask, [0, 1]).all()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem

    # Keep full floating-point probabilities for geometry experiments.
    np.save(output_dir / f"{stem}_probabilities.npy", probabilities)

    # PNG uses 0/255 for convenient viewing.
    # The Python API returns 0/1.
    Image.fromarray(mask * 255).save(
        output_dir / f"{stem}_mask.png"
    )

    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[mask.astype(bool)] = [1, 0, 0, 0.65]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original image")

    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(overlay)
    axes[1].set_title("Original-resolution prediction")

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(
        output_dir / f"{stem}_overlay.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    metadata = {
        "image_filename": args.image.name,
        "original_hw": list(image.shape[:2]),
        "output_hw": list(mask.shape),
        "threshold": predictor.threshold,
        "checkpoint_epoch": predictor.epoch,
        "checkpoint_sha256": hashlib.sha256(
            args.checkpoint.read_bytes()
        ).hexdigest(),
        "probability_dtype": str(probabilities.dtype),
        "api_mask_values": [0, 1],
        "png_mask_values": [0, 255],
        "coordinates": (
            "Original image pixels: row=y, column=x; "
            "origin at top left."
        ),
        "meaning": (
            "Combined aponeurosis foreground; "
            "boundaries are not assigned anatomical identities."
        ),
        "physical_units": (
            "No pixel-to-mm conversion performed."
        ),
    }

    (output_dir / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Device:", predictor.device)
    print("Checkpoint epoch:", predictor.epoch)
    print("Original image shape:", image.shape)
    print("Probability-map shape:", probabilities.shape)
    print("Binary-mask shape:", mask.shape)
    print("Mask values:", np.unique(mask).tolist())
    print("Output checks passed.")
    print("Saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    main(parser.parse_args())