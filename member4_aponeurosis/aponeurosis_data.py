from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class AponeurosisDataset(Dataset):
    def __init__(self, workspace_root, split, size=512):
        self.workspace = Path(workspace_root).resolve()
        self.size = size

        manifest = pd.read_csv(
            self.workspace
            / "metadata"
            / "baseline_segmentation_manifest_v2.csv"
        )

        approved = (
            manifest["use_for_baseline"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        self.rows = manifest.loc[
            manifest["dataset"].eq("Aponeurosis")
            & manifest["split"].eq(split)
            & approved
        ].reset_index(drop=True)

        if self.rows.empty:
            raise ValueError(f"No examples found for split: {split}")

        roots = [
            folder.parent
            for folder in self.workspace.glob("*/apo_imgs_v1")
        ]

        if (self.workspace / "apo_imgs_v1").is_dir():
            roots.append(self.workspace)

        if len(roots) != 1:
            raise RuntimeError(
                f"Expected one dataset folder, found: {roots}"
            )

        self.data_root = roots[0]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]

        image = tifffile.imread(
            self.data_root / row["image_path"]
        )
        mask = tifffile.imread(
            self.data_root / row["mask_path"]
        )

        # The audit reports uint8 images and binary uint8 masks.
        # Stop if a file differs from those expectations.
        if image.dtype != np.uint8:
            raise ValueError(
                f"Unexpected image dtype: {row['filename']}"
            )

        if mask.ndim != 2:
            raise ValueError(
                f"Expected a 2D mask: {row['filename']}"
            )

        if not np.isin(mask, [0, 255]).all():
            raise ValueError(
                f"Unexpected mask values: {row['filename']}"
            )

        original_h, original_w = image.shape[:2]

        # Convert RGB or grayscale ultrasound to one grayscale channel.
        image_pil = Image.fromarray(image).convert("L")

        # Standardize annotation foreground to 1, background to 0.
        foreground_value = int(
            row["candidate_foreground_value"]
        )
        binary_mask = (mask == foreground_value).astype(np.uint8)
        mask_pil = Image.fromarray(binary_mask)

        # Provisional alignment rule for mismatched dimensions.
        if mask.shape != (original_h, original_w):
            mask_pil = mask_pil.resize(
                (original_w, original_h),
                Image.Resampling.NEAREST,
            )

        # Preserve the image's aspect ratio, then pad to a square.
        scale = self.size / max(original_h, original_w)

        resized_h = max(1, round(original_h * scale))
        resized_w = max(1, round(original_w * scale))

        image_pil = image_pil.resize(
            (resized_w, resized_h),
            Image.Resampling.BILINEAR,
        )
        mask_pil = mask_pil.resize(
            (resized_w, resized_h),
            Image.Resampling.NEAREST,
        )

        top = (self.size - resized_h) // 2
        left = (self.size - resized_w) // 2

        image_canvas = np.zeros(
            (self.size, self.size), dtype=np.float32
        )
        mask_canvas = np.zeros_like(image_canvas)
        valid_canvas = np.zeros_like(image_canvas)

        region = (
            slice(top, top + resized_h),
            slice(left, left + resized_w),
        )

        # Normalization is valid here because we verified uint8.
        image_canvas[region] = (
            np.asarray(image_pil, dtype=np.float32) / 255.0
        )
        mask_canvas[region] = np.asarray(
            mask_pil, dtype=np.float32
        )
        valid_canvas[region] = 1.0

        return {
            "image": torch.from_numpy(image_canvas).unsqueeze(0),
            "mask": torch.from_numpy(mask_canvas).unsqueeze(0),
            "valid": torch.from_numpy(valid_canvas).unsqueeze(0),
            "filename": row["filename"],
            "original_hw": torch.tensor([original_h, original_w]),
            "resized_hw": torch.tensor([resized_h, resized_w]),
            "padding_top_left": torch.tensor([top, left]),
        }


def check_batch(workspace_root):
    train_data = AponeurosisDataset(workspace_root, "train")
    val_data = AponeurosisDataset(workspace_root, "validation")

    loader = DataLoader(
        train_data,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
    )

    batch = next(iter(loader))

    print("Training pairs:", len(train_data))
    print("Validation pairs:", len(val_data))
    print("Image batch:", batch["image"].shape)
    print("Mask batch:", batch["mask"].shape)
    print("Image range:", batch["image"].min().item(),
          batch["image"].max().item())
    print("Mask values:", torch.unique(batch["mask"]).tolist())
    print("Files:", batch["filename"])

    assert torch.isfinite(batch["image"]).all()
    assert torch.isfinite(batch["mask"]).all()
    assert batch["image"].shape == batch["mask"].shape
    assert ((batch["mask"] == 0) | (batch["mask"] == 1)).all()
    assert (batch["mask"].flatten(1).sum(1) > 0).all()

    # Check that the batch can be transferred to the GPU.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    gpu_images = batch["image"].to("cuda")
    print("Batch device:", gpu_images.device)

    # Display the actual processed inputs we will train on.
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for i in range(2):
        image = batch["image"][i, 0].numpy()
        mask = batch["mask"][i, 0].numpy()

        axes[i, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_title(batch["filename"][i])

        axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Processed mask")

        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask.astype(bool)] = [1, 0, 0, 0.65]

        axes[i, 2].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Processed overlay")

        for axis in axes[i]:
            axis.axis("off")

    fig.tight_layout()

    output_dir = Path(workspace_root).resolve() / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "training_batch_check.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Picture saved to:", output_path)
    print("Batch checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root", type=Path, required=True
    )
    args = parser.parse_args()
    check_batch(args.workspace_root)