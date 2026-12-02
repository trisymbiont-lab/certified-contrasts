"""Small immutable configurations shared by the public estimators."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LogicConfig:
    n_clauses: int = 8
    k: int = 2
    epochs: int = 100
    restarts: int = 2
    batch_size: int = 256
    learning_rate: float = 0.003
    weight_decay: float = 1e-4
    l1_weight: float = 1e-4
    load_balance_weight: float = 0.01
    validation_interval: int = 10
    patience: int = 40
    selection_temperature: float = 0.5
    expert_min_weight: float = 0.05
    device: str = "cpu"

    def __post_init__(self):
        for name in ("n_clauses", "k", "epochs", "restarts", "batch_size",
                     "validation_interval", "patience"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        import math
        for name in ("learning_rate", "weight_decay", "l1_weight", "load_balance_weight",
                     "selection_temperature", "expert_min_weight"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if min(self.learning_rate, self.selection_temperature, self.expert_min_weight) <= 0:
            raise ValueError("learning_rate, selection_temperature and expert_min_weight must be positive")

    def fit_options(self, seed):
        return dict(epochs=self.epochs, max_restarts=self.restarts,
                    batch_size=self.batch_size, learning_rate=self.learning_rate,
                    weight_decay=self.weight_decay, l1_weight=self.l1_weight,
                    load_balance_weight=self.load_balance_weight,
                    validation_interval=self.validation_interval, patience=self.patience,
                    selection_temperature=self.selection_temperature,
                    device=self.device, seed=seed)


@dataclass(frozen=True)
class SymbolicConfig:
    ridge_alpha: float = 0.0
    library: str = "full"
    max_terms: int = 6
    max_features: int | None = 48
    folds: int = 5
    complexity_penalty: float = 1e-5
    minimum_improvement: float = 0.02
    minimum_marginal_improvement: float = 0.002
    minimum_effect_improvement: float | None = None
    minimum_acceptance_improvement: float = 0.01
    acceptance_complexity_penalty: float = 1e-5

    def __post_init__(self):
        import math
        if self.library not in ("full", "quadratic", "interactions"):
            raise ValueError("library must be full, quadratic, or interactions")
        if not math.isfinite(self.ridge_alpha) or self.ridge_alpha < 0:
            raise ValueError("ridge_alpha must be finite and nonnegative")
        for name in ("max_terms", "folds", "max_features"):
            v = getattr(self, name)
            if name == "max_features" and v is None:
                continue
            if not isinstance(v, int) or isinstance(v, bool) or v < (2 if name == "folds" else 1):
                raise ValueError(f"invalid {name}")
        for name in ("complexity_penalty", "minimum_improvement", "minimum_marginal_improvement",
                     "minimum_effect_improvement", "minimum_acceptance_improvement",
                     "acceptance_complexity_penalty"):
            v = getattr(self, name)
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
