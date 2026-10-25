from pathlib import Path
import argparse

import torch

from aponeurosis_data import AponeurosisDataset
from predict_aponeurosis import prepare_image, read_image


def main(workspace_root):
    checked = 0

    for split in ["train", "validation"]:
        dataset = AponeurosisDataset(
            workspace_root, split=split, size=512
        )

        # Check a small set covering different image formats,
        # including the flagged validation pair.
        filenames = {
            "image_0000.tif",
            "image_0428.tif",
            "image_0455.tif",
            "image_1044.tif",
        }

        for index, row in dataset.rows.iterrows():
            if row["filename"] not in filenames:
                continue

            training_sample = dataset[index]

            original = read_image(
                dataset.data_root / row["image_path"]
            )
            inference_tensor, metadata = prepare_image(
                original, size=512
            )

            assert torch.equal(
                inference_tensor[0],
                training_sample["image"],
            ), f"Image preprocessing differs: {row['filename']}"

            for key in [
                "original_hw",
                "resized_hw",
                "padding_top_left",
            ]:
                assert (
                    metadata[key] == training_sample[key].tolist()
                ), f"Metadata differs: {row['filename']} / {key}"

            checked += 1
            print(f"Exact match: {row['filename']} ({split})")

    assert checked == 4, f"Expected 4 examples, checked {checked}"
    print("Training/inference preprocessing checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root", type=Path, required=True
    )
    args = parser.parse_args()
    main(args.workspace_root)