"""Train-set-only normalization; absent feature vectors remain identically zero."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from researcher07.contracts.schema import FusionDataset


@dataclass
class ModalityNormalizer:
    image_mean: np.ndarray
    image_std: np.ndarray
    clinical_mean: np.ndarray
    clinical_std: np.ndarray

    @classmethod
    def fit(cls, train: FusionDataset) -> "ModalityNormalizer":
        """Fit statistics only on observed training modalities."""
        def stats(features: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            observed = features[mask.astype(bool)]
            if len(observed) < 2:
                raise ValueError("At least two observed training cases required for normalization")
            mean = observed.mean(axis=0)
            std = observed.std(axis=0)
            return mean, np.maximum(std, 1e-6)
        im, istd = stats(train.image_features, train.image_mask)
        cm, cstd = stats(train.clinical_features, train.clinical_mask)
        return cls(im, istd, cm, cstd)

    def transform(self, data: FusionDataset) -> FusionDataset:
        """Normalize *only* present features using training statistics."""
        kwargs = {name: getattr(data, name).copy() for name in data.__dataclass_fields__}
        for name, mask_name, mean, std in (("image_features", "image_mask", self.image_mean,
                                              self.image_std),
                                             ("clinical_features", "clinical_mask",
                                              self.clinical_mean, self.clinical_std)):
            if kwargs[name].shape[1] != len(mean):
                raise ValueError(f"Wrong dimension for {name}")
            available = kwargs[mask_name].astype(bool)
            kwargs[name][available] = (kwargs[name][available] - mean) / std
            kwargs[name][~available] = 0
        return FusionDataset(**kwargs).validate()

    def save(self, path: str | Path) -> None:
        """Export normalization parameters in safe NPZ format."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, image_mean=self.image_mean, image_std=self.image_std,
                            clinical_mean=self.clinical_mean, clinical_std=self.clinical_std)

    @classmethod
    def load(cls, path: str | Path) -> "ModalityNormalizer":
        """Reload trusted numeric parameters without pickle support."""
        with np.load(path, allow_pickle=False) as z:
            result = cls(**{key: z[key].copy() for key in
                           ("image_mean", "image_std", "clinical_mean", "clinical_std")})
        if any(not np.isfinite(x).all() for x in result.__dict__.values()):
            raise ValueError("Normalizer contains nonfinite values")
        return result
