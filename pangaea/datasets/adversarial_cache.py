import random
from pathlib import Path

import torch
from torch.utils.data import Dataset


class AdversarialMixDataset(Dataset):
    """Wraps a clean (already-preprocessed) train dataset, swapping in precomputed adversarial
    samples for a configurable fraction of accesses.

    Cached samples are produced by ``generate_adversarial_samples.py`` and stored one file per
    dataset index as ``{cache_dir}/{index:07d}.pt``, containing ``{"image": {...}, "target": ...}``
    already in final (cropped/resized/normalized/perturbed) form -- i.e. exactly what the clean
    dataset's ``__getitem__`` would otherwise produce for that index.

    Uses the module-level ``random`` RNG so per-worker reproducibility follows the same convention
    as the rest of the training pipeline (``pangaea.utils.utils.seed_worker`` reseeds ``random`` per
    DataLoader worker from ``cfg.seed``).
    """

    def __init__(
        self,
        clean_dataset: Dataset,
        cache_dir: str,
        adv_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        # forward attributes (num_classes, ignore_index, classes, split, ...) the same way
        # GeoFMDataset/GeoFMSubset already do, so this stays a drop-in replacement for train_dataset.
        self.__dict__.update(getattr(clean_dataset, "__dict__", {}))

        self.clean_dataset = clean_dataset
        self.cache_dir = Path(cache_dir)
        self.adv_ratio = adv_ratio

        if not self.cache_dir.is_dir():
            raise FileNotFoundError(f"Adversarial cache directory not found: {self.cache_dir}")

    def __len__(self) -> int:
        return len(self.clean_dataset)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if self.adv_ratio > 0.0 and random.random() < self.adv_ratio:
            cache_path = self.cache_dir / f"{i:07d}.pt"
            if cache_path.exists():
                return torch.load(cache_path, weights_only=False)
        return self.clean_dataset[i]
