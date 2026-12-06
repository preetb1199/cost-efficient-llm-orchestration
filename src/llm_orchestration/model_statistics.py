"""Validated data schemas for LLM model statistics and benchmark datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    """Validated statistical profile of a single binary-classification LLM.

    Attributes:
        rank: 1-based ranking index (e.g., by average accuracy).
        name: Human-readable model display name.
        model_id: Provider/OpenRouter identifier.
        gamma_a: True positive rate P(Y = A | theta = A) in (0.5, 1.0).
        gamma_b: True negative rate P(Y = B | theta = B) in (0.5, 1.0).
        cost_cents: Mean monetary inference cost per query in cents (> 0).
        mean_latency_s: Mean response latency mu_j in seconds (> 0) used in
            deterministic Bellman benchmarks and specialist selection.
        repeat_latency_means: Optional tuple of R per-repeat mean latencies (s)
            for reconstructing the R-component Gamma mixture waiting-time model.
        repeat_latency_vars: Optional tuple of R per-repeat latency variances (s^2).
        accuracy: Optional average classification accuracy.
        f1: Optional average F1 score.
        sampling_latency_mean_s: Optional pooled sample mean latency across repeats.
        sampling_latency_var_s2: Optional pooled sample variance across repeats.
    """

    rank: int
    name: str
    model_id: str
    gamma_a: float
    gamma_b: float
    cost_cents: float
    mean_latency_s: float
    repeat_latency_means: Optional[Tuple[float, ...]] = None
    repeat_latency_vars: Optional[Tuple[float, ...]] = None
    accuracy: Optional[float] = None
    f1: Optional[float] = None
    sampling_latency_mean_s: Optional[float] = None
    sampling_latency_var_s2: Optional[float] = None

    def __post_init__(self) -> None:
        if not (0.5 < self.gamma_a < 1.0):
            raise ValueError(
                f"Model '{self.name}': gamma_a={self.gamma_a} must lie strictly in (0.5, 1.0)."
            )
        if not (0.5 < self.gamma_b < 1.0):
            raise ValueError(
                f"Model '{self.name}': gamma_b={self.gamma_b} must lie strictly in (0.5, 1.0)."
            )
        if self.cost_cents <= 0.0:
            raise ValueError(
                f"Model '{self.name}': cost_cents={self.cost_cents} must be positive."
            )
        if self.mean_latency_s <= 0.0:
            raise ValueError(
                f"Model '{self.name}': mean_latency_s={self.mean_latency_s} must be positive."
            )
        if (self.repeat_latency_means is None) != (self.repeat_latency_vars is None):
            raise ValueError(
                f"Model '{self.name}': repeat_latency_means and repeat_latency_vars must both be set or both None."
            )
        if self.repeat_latency_means is not None and self.repeat_latency_vars is not None:
            if len(self.repeat_latency_means) == 0 or len(self.repeat_latency_means) != len(
                self.repeat_latency_vars
            ):
                raise ValueError(
                    f"Model '{self.name}': repeat latency means and variances must have equal non-zero length."
                )
            for idx, (m, v) in enumerate(
                zip(self.repeat_latency_means, self.repeat_latency_vars), start=1
            ):
                if m <= 0.0:
                    raise ValueError(
                        f"Model '{self.name}' repeat {idx}: mean latency {m} must be > 0."
                    )
                if v < 0.0:
                    raise ValueError(
                        f"Model '{self.name}' repeat {idx}: latency variance {v} must be >= 0."
                    )


@dataclass(frozen=True)
class ModelDataset:
    """Validated collection of candidate LLMs with provenance metadata."""

    models: Tuple[ModelSpec, ...]
    name: str = "unnamed_dataset"
    provenance: str = "unspecified"
    notes: str = ""
    _index_by_name: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.models) == 0:
            raise ValueError("ModelDataset must contain at least one ModelSpec.")
        names = [m.name for m in self.models]
        if len(set(names)) != len(names):
            raise ValueError("Model names in ModelDataset must be unique.")
        object.__setattr__(self, "_index_by_name", {m.name: i for i, m in enumerate(self.models)})

    def __len__(self) -> int:
        return len(self.models)

    def __getitem__(self, idx: int) -> ModelSpec:
        return self.models[idx]

    def index_of(self, name: str) -> int:
        return self._index_by_name[name]

    def subset(self, indices: Sequence[int], name: Optional[str] = None) -> "ModelDataset":
        sub_models = tuple(self.models[i] for i in indices)
        return ModelDataset(
            models=sub_models,
            name=name or f"{self.name}_subset_{len(sub_models)}",
            provenance=self.provenance,
            notes=self.notes,
        )

    @property
    def gamma_a(self) -> np.ndarray:
        return np.array([m.gamma_a for m in self.models], dtype=np.float64)

    @property
    def gamma_b(self) -> np.ndarray:
        return np.array([m.gamma_b for m in self.models], dtype=np.float64)

    @property
    def cost_cents(self) -> np.ndarray:
        return np.array([m.cost_cents for m in self.models], dtype=np.float64)

    @property
    def mean_latency_s(self) -> np.ndarray:
        return np.array([m.mean_latency_s for m in self.models], dtype=np.float64)

    @property
    def names(self) -> List[str]:
        return [m.name for m in self.models]

    @property
    def has_repeat_latencies(self) -> bool:
        return all(m.repeat_latency_means is not None for m in self.models)


def build_example_two_specialist_dataset() -> ModelDataset:
    """Construct an analytically tractable synthetic dataset with complementary specialists.

    Note the asymmetric KL-divergence property of binary channels:
    a high-TNR (low false-positive) model yields larger I_A (confirming theta = A),
    whereas a high-TPR (low false-negative) model yields larger I_B (confirming theta = B).
    """
    models = (
        ModelSpec(
            rank=1,
            name="Synthetic-Specialist-A",
            model_id="synthetic/spec-a",
            gamma_a=0.72,
            gamma_b=0.92,
            cost_cents=0.10,
            mean_latency_s=4.0,
            repeat_latency_means=(3.8, 4.0, 4.2),
            repeat_latency_vars=(0.64, 0.80, 0.96),
            accuracy=0.82,
        ),
        ModelSpec(
            rank=2,
            name="Synthetic-Specialist-B",
            model_id="synthetic/spec-b",
            gamma_a=0.92,
            gamma_b=0.72,
            cost_cents=0.10,
            mean_latency_s=4.0,
            repeat_latency_means=(3.8, 4.0, 4.2),
            repeat_latency_vars=(0.64, 0.80, 0.96),
            accuracy=0.82,
        ),
        ModelSpec(
            rank=3,
            name="Synthetic-Generalist",
            model_id="synthetic/generalist",
            gamma_a=0.84,
            gamma_b=0.84,
            cost_cents=0.22,
            mean_latency_s=8.0,
            repeat_latency_means=(7.5, 8.0, 8.5),
            repeat_latency_vars=(2.0, 2.5, 3.0),
            accuracy=0.84,
        ),
    )
    return ModelDataset(
        models=models,
        name="synthetic_complementary_example",
        provenance="synthetic_validation_example",
        notes="Analytically tractable 3-model synthetic example for unit tests and verification.",
    )
