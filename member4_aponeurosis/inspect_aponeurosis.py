from pathlib import Path
import ast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile


import argparse

parser = argparse.ArgumentParser(
    description="Inspect UMUD aponeurosis image-mask pairs."
)

parser.add_argument(
    "--workspace-root",
    type=Path,
    required=True,
    help="Folder containing metadata and the extracted Kaggle dataset.",
)

args = parser.parse_args()
PROJECT_ROOT = args.workspace_root.resolve()


METADATA = PROJECT_ROOT / "metadata"

manifest = pd.read_csv(
    METADATA / "baseline_segmentation_manifest_v2.csv"
)

audit = pd.read_csv(
    METADATA / "training_audit.csv"
)


approved = (
    manifest["use_for_baseline"]
    .astype(str)
    .str.lower()
    .eq("true")
)

pairs = manifest.loc[
    manifest["dataset"].eq("Aponeurosis") & approved
].copy()

print("Aponeurosis pairs:", len(pairs))
print("\nSplit counts:")
print(pairs["split"].value_counts())


possible_roots = [
    folder.parent
    for folder in PROJECT_ROOT.glob("*/apo_imgs_v1")
]

if (PROJECT_ROOT / "apo_imgs_v1").is_dir():
    possible_roots.append(PROJECT_ROOT)

if len(possible_roots) != 1:
    raise RuntimeError(
        "Could not identify exactly one dataset folder. "
        f"Found: {possible_roots}"
    )

DATA_ROOT = possible_roots[0]
print("\nDataset folder:", DATA_ROOT)


pairs["local_image"] = pairs["image_path"].map(
    lambda path: DATA_ROOT / path
)

pairs["local_mask"] = pairs["mask_path"].map(
    lambda path: DATA_ROOT / path
)

missing = pairs.loc[
    ~pairs["local_image"].map(Path.is_file)
    | ~pairs["local_mask"].map(Path.is_file)
]

print("\nPairs with missing files:", len(missing))

if not missing.empty:
    print(missing[["filename", "image_path", "mask_path"]].head())
    raise RuntimeError("Some files were not found. Check the folder paths.")


details = audit.loc[
    audit["dataset"].eq("Aponeurosis"),
    ["dataset", "filename", "image_shape", "mask_shape"],
]

pairs = pairs.merge(
    details,
    on=["dataset", "filename"],
    validate="one_to_one",
)

matching_dimensions = pairs.apply(
    lambda row: (
        ast.literal_eval(row["image_shape"])[:2]
        == ast.literal_eval(row["mask_shape"])[:2]
    ),
    axis=1,
)

examples = pairs.loc[
    pairs["split"].eq("train") & matching_dimensions
]

if examples.empty:
    raise RuntimeError("No training pair with matching dimensions was found.")

example = examples.iloc[0]

image = tifffile.imread(example["local_image"])
mask = tifffile.imread(example["local_mask"])

if image.shape[:2] != mask.shape[:2] or mask.ndim != 2:
    raise RuntimeError("The actual image/mask shapes need further inspection.")

foreground_value = int(example["candidate_foreground_value"])


foreground = mask == foreground_value

print("\nSelected image:", example["filename"])
print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Mask pixel values:", np.unique(mask))
print("Candidate foreground value:", foreground_value)


fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original ultrasound")

axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Original annotation mask")

overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
overlay[foreground] = [1.0, 0.0, 0.0, 0.65]

axes[2].imshow(image, cmap="gray")
axes[2].imshow(overlay)
axes[2].set_title("Candidate annotation in red")

for axis in axes:
    axis.axis("off")

fig.suptitle(example["filename"])
plt.tight_layout()

OUTPUTS = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

output_path = OUTPUTS / "first_pair_inspection.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")

print("\nInspection image saved to:", output_path)

plt.close(fig)