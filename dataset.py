"""
Poster Project: dataset.py

Create the CIFAR-10 dataset to be used in the experiments.

"""
import torch
from torch.utils.data import random_split
from torchvision import datasets, transforms

SEED = 42

def main():
    torch.manual_seed(SEED)

    transform = transforms.ToTensor()

    train_dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_set, calibration_set = random_split(
        train_dataset,
        [40000, 10000],
        generator=torch.Generator().manual_seed(SEED)
    )

    print("CIFAR-10 Dataset Statistics")
    print("---------------------------")
    print(f"Training images: {len(train_set)}")
    print(f"Calibration images: {len(calibration_set)}")
    print(f"Testing images: {len(test_dataset)}")
    print(f"Classes: {train_dataset.classes}")
    print(f"Image shape: {train_dataset[0][0].shape}")


if __name__ == "__main__":
    main()
