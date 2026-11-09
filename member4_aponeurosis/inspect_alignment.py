from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image


# Read the workspace location from the terminal command.
parser = argparse.ArgumentParser()

parser.add_argument(
    "--workspace-root",
    type=Path,
    required=True,
)

args = parser.parse_args()
workspace = args.workspace_root.resolve()


# Load Member 1's file list and inspection results.
metadata = workspace / "metadata"

manifest = pd.read_csv(
    metadata / "baseline_segmentation_manifest_v2.csv"
)

audit = pd.read_csv(
    metadata / "training_audit.csv"
)

approved = (
    manifest["use_for_baseline"]
    .astype(str)
    .str.lower()
    .eq("true")
)

# Inspect training examples while developing preprocessing.
pairs = manifest.loc[
    manifest["dataset"].eq("Aponeurosis")
    & manifest["split"].eq("train")
    & approved
].copy()

details = audit.loc[
    audit["dataset"].eq("Aponeurosis"),
    ["dataset", "filename", "image_shape", "mask_shape"],
]

pairs = pairs.merge(
    details,
    on=["dataset", "filename"],
    validate="one_to_one",
)


# Find the extracted Kaggle dataset.
roots = [
    folder.parent
    for folder in workspace.glob("*/apo_imgs_v1")
]

if (workspace / "apo_imgs_v1").is_dir():
    roots.append(workspace)

if len(roots) != 1:
    raise RuntimeError(
        f"Expected one dataset folder, found: {roots}"
    )

data_root = roots[0]


# Select one training example per dimension/foreground combination.
group_columns = [
    "image_shape",
    "mask_shape",
    "candidate_foreground_value",
]

# Shuffle reproducibly, then select up to five training examples per group.
examples = (
    pairs.sample(frac=1, random_state=42)
    .groupby(group_columns, sort=False)
    .head(5)
)

print("\nSelected examples by group:")
print(examples.groupby(group_columns).size())

output_dir = workspace / "outputs" / "alignment_review"
output_dir.mkdir(parents=True, exist_ok=True)

print("Representative training pairs:", len(examples))


for _, row in examples.iterrows():
    image = tifffile.imread(data_root / row["image_path"])
    mask = tifffile.imread(data_root / row["mask_path"])

    if mask.ndim != 2:
        raise RuntimeError(
            f"Expected a 2D mask for {row['filename']}, "
            f"got {mask.shape}"
        )

    foreground_value = int(row["candidate_foreground_value"])
    foreground = (mask == foreground_value).astype(np.uint8)

    height, width = image.shape[:2]
    same_size = mask.shape == (height, width)

    # Hypothesis for visual inspection:
    # stretch the mask to the image dimensions.
    # This is NOT an approved alignment correction.
    if same_size:
        candidate_mask = foreground
    else:
        candidate_mask = np.asarray(
            Image.fromarray(foreground).resize(
                (width, height),
                resample=Image.Resampling.NEAREST,
            )
        )

    overlay = np.zeros((height, width, 4), dtype=np.float32)
    overlay[candidate_mask.astype(bool)] = [1, 0, 0, 0.65]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(f"Original image: {height} × {width}")

    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(
        f"Original mask: {mask.shape[0]} × {mask.shape[1]}"
    )

    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(overlay)
    axes[2].set_title(
        "Original-size overlay"
        if same_size
        else "STRETCHED overlay — hypothesis only"
    )

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        f"{row['filename']} | "
        f"Candidate foreground: {foreground_value}"
    )

    fig.tight_layout()

    output_path = output_dir / f"{Path(row['filename']).stem}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(
        f"{row['filename']}: "
        f"image={image.shape}, mask={mask.shape}, "
        f"foreground={foreground_value}"
    )

print("\nReview pictures saved to:", output_dir)