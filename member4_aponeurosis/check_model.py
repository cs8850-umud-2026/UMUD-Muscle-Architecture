from pathlib import Path
import argparse

import torch
from torch.utils.data import DataLoader

from aponeurosis_data import AponeurosisDataset
from unet import SmallUNet, segmentation_loss


def main(workspace_root):
    torch.manual_seed(42)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")

    dataset = AponeurosisDataset(
        workspace_root,
        split="train",
        size=512,
    )

    # One image keeps the first memory check small.
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["image"].to(device)
    targets = batch["mask"].to(device)
    valid = batch["valid"].to(device)

    model = SmallUNet(base_channels=16).to(device)
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model parameters:", parameter_count)
    print("Input shape:", images.shape)

    torch.cuda.reset_peak_memory_stats()

    # Save a copy so we can verify that learning updates a weight.
    before = model.output.weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)

    # Forward pass: produce pixel scores.
    logits = model(images)

    assert logits.shape == targets.shape
    assert torch.isfinite(logits).all()

    loss = segmentation_loss(logits, targets, valid)

    if not torch.isfinite(loss):
        raise RuntimeError("Loss is not finite.")

    # Backward pass: calculate how weights should change.
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if any(
        gradient is None
        or not torch.isfinite(gradient).all().item()
        for gradient in gradients
    ):
        raise RuntimeError("Missing or non-finite gradients.")

    # Apply one learning update.
    optimizer.step()
    torch.cuda.synchronize()

    changed = not torch.equal(
        before, model.output.weight.detach()
    )

    if not changed:
        raise RuntimeError("Output weights did not change.")

    peak_mb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    print("Output shape:", logits.shape)
    print("Loss:", round(loss.item(), 6))
    print("Output weights changed:", changed)
    print("Peak allocated GPU memory (MB):", round(peak_mb, 1))
    print("Model learning-step check passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root", type=Path, required=True
    )
    args = parser.parse_args()
    main(args.workspace_root)