"""Stable input contract for researcher 05 (no invented upstream architecture)."""
from __future__ import annotations
from pathlib import Path
from researcher07.data.adapters import read_external_csv
from researcher07.contracts.schema import FusionDataset


class Researcher05Adapter:
    """Versioned interface for paired features and/or probability exports."""
    contract_version = "1.0"

    def __init__(self, image_dim: int, clinical_dim: int):
        if min(image_dim, clinical_dim) <= 0:
            raise ValueError("Feature dimensions must be positive")
        self.image_dim = image_dim
        self.clinical_dim = clinical_dim

    def read_csv(self, path: str | Path) -> FusionDataset:
        """Load pseudonymous paired researcher outputs into aligned arrays."""
        return read_external_csv(path, self.image_dim, self.clinical_dim)
