"""
NIH ChestX-ray14 Dataset utilities.

This module implements a PyTorch Dataset that:
- Parses the official NIH14 CSV (Data_Entry_2017.csv or compatible names)
- Creates multi-label targets for the 14 diseases (ignores 'No Finding')
- Splits deterministically into train/val/test subsets
- Resolves image files across common directory layouts by searching recursively

Use with DataLoader to feed the training script. The dataset returns (image_tensor, target_tensor).
"""

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from densenet_chestxray import NIH14_CLASSES


class NIH14Dataset(Dataset):
    """
    NIH ChestX-ray14 dataset loader with robust CSV and image discovery.

    Parameters
    - root_dir: path to extracted NIH14 dataset folder
    - split: 'train' | 'val' | 'test'
    - transform: torchvision transforms to apply to PIL images
    - val_split/test_split: fractions for validation and test subsets
    - random_seed: seed to make the split deterministic
    - csv_path: optional explicit path to the CSV if it is in a non-standard location
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        val_split: float = 0.1,
        test_split: float = 0.1,
        random_seed: int = 42,
        csv_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.root = Path(root_dir)
        self.transform = transform
        self.classes = NIH14_CLASSES
        self.class_to_index = {c: i for i, c in enumerate(self.classes)}

        # Locate CSV file (try common names, then recursive search)
        self.csv_path = self._find_csv(Path(csv_path) if csv_path else None)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Missing CSV: {self.csv_path}")

        # Parse the CSV into (image_name, multi_hot_target) pairs
        rows: List[Tuple[str, List[int]]] = []
        with open(self.csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img = row["Image Index"]
                labels_raw = row["Finding Labels"].split("|")
                target = [0] * len(self.classes)
                for lab in labels_raw:
                    # Skip 'No Finding' as it indicates absence of listed diseases
                    if lab == "No Finding":
                        continue
                    if lab in self.class_to_index:
                        target[self.class_to_index[lab]] = 1
                rows.append((img, target))

        # Deterministic split into train/val/test using a fixed seed
        g = torch.Generator()
        g.manual_seed(random_seed)
        perm = torch.randperm(len(rows), generator=g).tolist()
        rows = [rows[i] for i in perm]
        n = len(rows)
        n_test = int(n * test_split)
        n_val = int(n * val_split)
        n_train = n - n_val - n_test

        if split == "train":
            self.samples = rows[:n_train]
        elif split == "val":
            self.samples = rows[n_train:n_train + n_val]
        elif split == "test":
            self.samples = rows[n_train + n_val:]
        else:
            raise ValueError("split must be one of 'train','val','test'")

        # Collect candidate image directories recursively (folders named 'images' or starting with 'images')
        img_dirs: List[Path] = []
        for p in self.root.rglob("*"):
            if p.is_dir() and (p.name == "images" or p.name.startswith("images")):
                img_dirs.append(p)
        if (self.root / "images").is_dir():
            img_dirs.append(self.root / "images")
        self.image_dirs = img_dirs

    def _find_csv(self, user_csv: Optional[Path]) -> Path:
        """Find the NIH14 CSV by checking common filenames, then searching recursively."""
        if user_csv and user_csv.exists():
            return user_csv
        candidates = [
            self.root / "Data_Entry_2017.csv",
            self.root / "Data_Entry_2017_v2020.csv",
            self.root / "Data_Entry_2017_v3.csv",
        ]
        for c in candidates:
            if c.exists():
                return c
        for p in self.root.rglob("*.csv"):
            if p.name.startswith("Data_Entry_2017"):
                return p
        return self.root / "Data_Entry_2017.csv"

    def _resolve_image_path(self, image_name: str) -> Path:
        """Search known image folders, then do a fallback recursive search for the file name."""
        for base in self.image_dirs:
            p = base / image_name
            if p.exists():
                return p
        for p in self.root.rglob(image_name):
            return p
        raise FileNotFoundError(f"Image not found: {image_name}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """Load a single sample: returns (image_tensor, multi_hot_target_tensor)."""
        image_name, target_list = self.samples[idx]
        path = self._resolve_image_path(image_name)
        with Image.open(path) as im:
            im = im.convert("RGB")
        if self.transform:
            im = self.transform(im)
        target = torch.tensor(target_list, dtype=torch.float32)
        return im, target
