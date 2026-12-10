"""Run the CIFAR-10 temperature-scaling calibration experiment.

Quick start:
    python experiment.py --epochs 2 --train-limit 2000 --repeats 2

The full planned run uses all 40,000 training examples, five repeats per
calibration size, and the default calibration sizes. The network is trained
once; only its scalar temperature is refit for each sampled calibration set.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

from model import SmallCNN


DEFAULT_CALIBRATION_SIZES = (100, 200, 500, 1000, 5000)
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--output-dir", type=Path, default=Path("./results"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--calibration-sizes", type=int, nargs="+", default=list(DEFAULT_CALIBRATION_SIZES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=None,
                        help="Optional small training subset for a quick preliminary run.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--temperature-steps", type=int, default=100)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def make_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, DataLoader]:
    # Keep preprocessing simple and deterministic for the initial experiment.
    transform = transforms.ToTensor()
    full_train = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=transform)
    train_set, calibration_pool = random_split(
        full_train, (40000, 10000), generator=torch.Generator().manual_seed(args.seed)
    )

    if args.train_limit is not None:
        if args.train_limit < 1 or args.train_limit > len(train_set):
            raise ValueError(f"--train-limit must be between 1 and {len(train_set)}")
        generator = torch.Generator().manual_seed(args.seed + 1)
        chosen = torch.randperm(len(train_set), generator=generator)[:args.train_limit].tolist()
        train_set = Subset(train_set, chosen)

    common = {"batch_size": args.batch_size, "num_workers": args.num_workers,
              "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_set, shuffle=True, **common)
    calibration_loader = DataLoader(calibration_pool, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    print(f"Images: {len(train_set)} train, {len(calibration_pool)} calibration pool, {len(test_set)} test")
    print(f"Classes: {full_train.classes}")
    return train_loader, calibration_loader, test_loader


def train_model(model: nn.Module, loader: DataLoader, device: torch.device,
                epochs: int, learning_rate: float, weight_decay: float) -> None:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.train()
    for epoch in range(1, epochs + 1):
        loss_sum, correct, count = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_count = labels.size(0)
            loss_sum += loss.item() * batch_count
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += batch_count
        print(f"Epoch {epoch:02d}/{epochs}: train loss={loss_sum / count:.4f}, accuracy={correct / count:.4f}")


@torch.inference_mode()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_out, labels_out = [], []
    for images, labels in loader:
        logits_out.append(model(images.to(device)).cpu())
        labels_out.append(labels.cpu())
    return torch.cat(logits_out), torch.cat(labels_out)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, steps: int) -> float:
    """Fit one positive scalar T by minimizing calibration-set NLL."""
    log_temperature = nn.Parameter(torch.zeros((), dtype=logits.dtype))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=steps,
                                  line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        # Bounds prevent numerical overflow while preserving positivity of T.
        temperature = log_temperature.clamp(-5.0, 5.0).exp()
        loss = nn.functional.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().clamp(-5.0, 5.0).exp().item())


def metrics(logits: torch.Tensor, labels: torch.Tensor, bins: Iterable[int]) -> dict[str, float]:
    probabilities = logits.softmax(dim=1)
    confidences, predictions = probabilities.max(dim=1)
    accuracy = predictions.eq(labels).float().mean().item()
    result = {
        "nll": nn.functional.cross_entropy(logits, labels).item(),
        "accuracy": accuracy,
    }
    correct = predictions.eq(labels).float()
    for bin_count in bins:
        ece = torch.zeros((), dtype=logits.dtype)
        edges = torch.linspace(0.0, 1.0, bin_count + 1)
        for index in range(bin_count):
            # Equal-width bins; include confidence=1.0 in the final bin.
            in_bin = (confidences >= edges[index]) & (confidences < edges[index + 1])
            if index == bin_count - 1:
                in_bin |= confidences.eq(edges[index + 1])
            if in_bin.any():
                ece += in_bin.float().mean() * (correct[in_bin].mean() - confidences[in_bin].mean()).abs()
        result[f"ece_{bin_count}"] = ece.item()
    return result


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reliability_curve(logits: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> tuple[list[float], list[float]]:
    probabilities = logits.softmax(dim=1)
    confidence, prediction = probabilities.max(dim=1)
    accuracy = prediction.eq(labels).float()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    mean_conf, mean_acc = [], []
    for index in range(bins):
        in_bin = (confidence >= edges[index]) & (confidence < edges[index + 1])
        if index == bins - 1:
            in_bin |= confidence.eq(edges[index + 1])
        if in_bin.any():
            mean_conf.append(confidence[in_bin].mean().item())
            mean_acc.append(accuracy[in_bin].mean().item())
    return mean_conf, mean_acc


def save_reliability_plot(path: Path, test_logits: torch.Tensor, test_labels: torch.Tensor,
                          temperatures: dict[int, float]) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    variants = [("Uncalibrated (T=1)", 1.0)]
    for size, values in temperatures.items():
        variants.append((f"n={size} (median T)", float(np.median(values))))
    for label, temperature in variants:
        confidence, accuracy = reliability_curve(test_logits / temperature, test_labels)
        ax.plot(confidence, accuracy, marker="o", label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Accuracy",
           title="CIFAR-10 test reliability diagram (15 bins)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_ece(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    sizes = sorted({int(row["calibration_size"]) for row in rows if row["condition"] == "temperature_scaled"})
    means, stds = [], []
    for size in sizes:
        values = [float(row["ece_15"]) for row in rows
                  if row["condition"] == "temperature_scaled" and int(row["calibration_size"]) == size]
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
    baseline = next(float(row["ece_15"]) for row in rows if row["condition"] == "uncalibrated")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(sizes, means, yerr=stds, marker="o", capsize=4, label="Temperature scaled (mean ± SD)")
    ax.axhline(baseline, color="tab:orange", linestyle="--", label=f"Uncalibrated: {baseline:.4f}")
    ax.set(xscale="log", xticks=sizes, xticklabels=[str(size) for size in sizes],
           xlabel="Calibration subset size", ylabel="Test ECE (15 equal-width bins)",
           title="Calibration set size and test ECE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.repeats < 1 or args.temperature_steps < 1:
        raise ValueError("epochs, repeats, and temperature-steps must be positive")
    if any(size < 1 or size > 10000 for size in args.calibration_sizes):
        raise ValueError("Calibration sizes must be between 1 and the 10,000-image pool")
    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    train_loader, calibration_loader, test_loader = make_loaders(args)
    model = SmallCNN().to(device)
    train_model(model, train_loader, device, args.epochs, args.learning_rate, args.weight_decay)

    # Freeze the trained network before fitting any calibration parameters.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    calibration_logits, calibration_labels = collect_logits(model, calibration_loader, device)
    temperatures_by_size: dict[int, list[float]] = {}
    for size in args.calibration_sizes:
        temperatures_by_size[size] = []
        for repeat in range(args.repeats):
            generator = torch.Generator().manual_seed(args.seed + size * 1009 + repeat)
            indices = torch.randperm(len(calibration_labels), generator=generator)[:size]
            temperature = fit_temperature(calibration_logits[indices], calibration_labels[indices], args.temperature_steps)
            temperatures_by_size[size].append(temperature)

    # The official test set is first used after all calibration temperatures are fitted.
    test_logits, test_labels = collect_logits(model, test_loader, device)
    rows: list[dict[str, float | int | str]] = []
    baseline = metrics(test_logits, test_labels, bins=(10, 15, 20))
    rows.append({"condition": "uncalibrated", "calibration_size": 0, "repeat": 0,
                 "temperature": 1.0, **baseline})
    for size in args.calibration_sizes:
        for repeat, temperature in enumerate(temperatures_by_size[size], start=1):
            result = metrics(test_logits / temperature, test_labels, bins=(10, 15, 20))
            rows.append({"condition": "temperature_scaled", "calibration_size": size,
                         "repeat": repeat, "temperature": temperature, **result})
            print(f"Calibration n={size:5d}, repeat={repeat}/{args.repeats}: "
                  f"T={temperature:.4f}, test ECE15={result['ece_15']:.4f}, NLL={result['nll']:.4f}")

    write_csv(args.output_dir / "metrics.csv", rows)
    (args.output_dir / "run_config.json").write_text(
        json.dumps({**vars(args), "device_used": str(device), "seed": args.seed},
                   default=str, indent=2), encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict()}, args.output_dir / "cnn_checkpoint.pt")
    plot_ece(args.output_dir / "ece_vs_calibration_size.png", rows)
    save_reliability_plot(args.output_dir / "reliability_diagram.png", test_logits, test_labels,
                          temperatures_by_size)
    print(f"Saved metrics, plots, config, and model checkpoint in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
