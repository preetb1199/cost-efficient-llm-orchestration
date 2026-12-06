"""Sequential sampling policies (Policy 2LLM, single-LLM, and custom switch rules)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .model_statistics import ModelDataset
from .specialist_selection import select_specialists


@dataclass(frozen=True)
class TwoLLMPolicy:
    """Sign-based two-LLM adaptive policy (Definition 2 of Li et al., 2026).

    At step t >= 1, given current log-likelihood ratio L_{t-1} and prior log-odds delta:
        - Query model `index_a` if (delta + L_{t-1}) >= switch_threshold
        - Query model `index_b` otherwise.

    Standard Policy 2LLM sets `switch_threshold = 0.0` (the posterior probability 0.5
    boundary). Setting `index_a == index_b` yields a single-LLM policy.
    """

    index_a: int
    index_b: int
    name_a: str
    name_b: str
    switch_threshold: float = 0.0

    @classmethod
    def from_specialist_selection(
        cls,
        dataset: ModelDataset,
        alpha: float,
        c_w: float,
        rho: float = 1.0,
        prior_a: float = 0.5,
        c0: float = 0.0,
        switch_threshold: float = 0.0,
    ) -> "TwoLLMPolicy":
        sel = select_specialists(
            dataset=dataset,
            alpha=alpha,
            c_w=c_w,
            rho=rho,
            prior_a=prior_a,
            c0=c0,
        )
        return cls(
            index_a=sel.index_a,
            index_b=sel.index_b,
            name_a=sel.name_a,
            name_b=sel.name_b,
            switch_threshold=switch_threshold,
        )

    @classmethod
    def single_model(cls, dataset: ModelDataset, index: int) -> "TwoLLMPolicy":
        name = dataset[index].name
        return cls(index_a=index, index_b=index, name_a=name, name_b=name, switch_threshold=0.0)

    def choose_model(self, posterior_log_odds: float) -> int:
        return self.index_a if posterior_log_odds >= self.switch_threshold else self.index_b

    @property
    def is_single_model(self) -> bool:
        return self.index_a == self.index_b

    def describe(self) -> str:
        if self.is_single_model:
            return f"Single-LLM ({self.name_a})"
        q_str = "" if self.switch_threshold == 0.0 else f" [q={self.switch_threshold:g}]"
        return f"2LLM (A: {self.name_a} | B: {self.name_b}){q_str}"
