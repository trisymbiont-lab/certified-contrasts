"""PyTorch TARNet/DragonNet baseline.

Curated from ``nrn_testing/baseline_models/torch_dragonnet.py`` on 2026-08-24.
The implementation follows the two-phase Shi-style training schedule and
supports the benchmark harness's designated validation partition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class EpsilonLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.epsilon = nn.Parameter(torch.randn(1, 1) * 0.01)

    def forward(self, like: torch.Tensor) -> torch.Tensor:
        return self.epsilon.expand(like.shape[0], 1)


class ShiDragonNetModule(nn.Module):
    def __init__(self, input_dim: int, *, dragonnet: bool, trunk_width: int = 200, head_width: int = 100) -> None:
        super().__init__()
        self.dragonnet = dragonnet
        w = trunk_width
        h = head_width
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, w),
            nn.ELU(),
            nn.Linear(w, w),
            nn.ELU(),
            nn.Linear(w, w),
            nn.ELU(),
        )
        self.t_head = nn.Sequential(nn.Linear(w if dragonnet else input_dim, 1), nn.Sigmoid())
        self.y0_head = nn.Sequential(nn.Linear(w, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, 1))
        self.y1_head = nn.Sequential(nn.Linear(w, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, 1))
        self.epsilon = EpsilonLayer()
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.05)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rep = self.trunk(x)
        g_source = rep if self.dragonnet else x
        g = self.t_head(g_source).clamp(1e-3, 1.0 - 1e-3)
        y0 = self.y0_head(rep)
        y1 = self.y1_head(rep)
        eps = self.epsilon(g)
        return y0, y1, g, eps


@dataclass(frozen=True)
class DragonNetConfig:
    kind: str = "tarnet"
    targeted_regularization: bool = False
    epochs_adam: int = 30
    epochs_sgd: int = 50
    batch_size: int = 64
    val_frac: float = 0.2
    patience_adam: int = 2
    patience_sgd: int = 20
    lr_adam: float = 1e-3
    lr_sgd: float = 1e-5
    reg_l2: float = 0.01
    tarreg_ratio: float = 1.0
    seed: int = 0
    device: str = "cpu"
    trunk_width: int = 200
    head_width: int = 100


def _factual_loss(y0: torch.Tensor, y1: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return ((1.0 - t) * (y - y0).square() + t * (y - y1).square()).sum()


def _l2_penalty(model: nn.Module) -> torch.Tensor:
    terms = [p.square().sum() for name, p in model.named_parameters() if "weight" in name]
    return torch.stack(terms).sum() if terms else torch.tensor(0.0, device=next(model.parameters()).device)


def _loss(model: ShiDragonNetModule, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, cfg: DragonNetConfig) -> torch.Tensor:
    y0, y1, g, eps = model(x)
    loss = _factual_loss(y0, y1, y, t)
    if cfg.kind == "dragonnet":
        loss = loss + nn.functional.binary_cross_entropy(g, t, reduction="sum")
    if cfg.targeted_regularization:
        g_safe = ((g + 0.01) / 1.02).clamp(1e-3, 1.0 - 1e-3)
        y_pred = t * y1 + (1.0 - t) * y0
        h = t / g_safe - (1.0 - t) / (1.0 - g_safe)
        loss = loss + cfg.tarreg_ratio * (y - (y_pred + eps * h)).square().sum()
    return loss + cfg.reg_l2 * _l2_penalty(model)


def _train_phase(
    model: ShiDragonNetModule,
    loader: DataLoader,
    val: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    patience: int,
    cfg: DragonNetConfig,
) -> None:
    best_state = None
    best_val = float("inf")
    stale = 0
    x_val, y_val, t_val = val
    for _ in range(epochs):
        model.train()
        for xb, yb, tb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model, xb, yb, tb, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite TARNet/DragonNet loss")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(_loss(model, x_val, y_val, t_val, cfg).cpu())
        if val_loss + 1e-8 < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)


def fit_predict_tau(
    x_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    cfg: DragonNetConfig,
    *,
    x_validation: np.ndarray | None = None,
    t_validation: np.ndarray | None = None,
    y_validation: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    x_arr = np.asarray(x_train, dtype=np.float32)
    t_arr = np.asarray(t_train, dtype=np.float32).reshape(-1, 1)
    y_scaler = StandardScaler().fit(np.asarray(y_train, dtype=float).reshape(-1, 1))
    y_arr = y_scaler.transform(np.asarray(y_train, dtype=float).reshape(-1, 1)).astype(np.float32)
    supplied = (
        x_validation is not None,
        t_validation is not None,
        y_validation is not None,
    )
    if any(supplied) and not all(supplied):
        raise ValueError(
            "x_validation, t_validation, and y_validation must be supplied together"
        )
    if all(supplied):
        xtr = torch.as_tensor(x_arr, device=device)
        ytr = torch.as_tensor(y_arr, device=device)
        ttr = torch.as_tensor(t_arr, device=device)
        xva = torch.as_tensor(np.asarray(x_validation, dtype=np.float32), device=device)
        yva = torch.as_tensor(
            y_scaler.transform(
                np.asarray(y_validation, dtype=float).reshape(-1, 1)
            ).astype(np.float32),
            device=device,
        )
        tva = torch.as_tensor(
            np.asarray(t_validation, dtype=np.float32).reshape(-1, 1),
            device=device,
        )
    else:
        idx_train, idx_val = train_test_split(
            np.arange(len(x_arr)),
            test_size=cfg.val_frac,
            random_state=cfg.seed,
            stratify=t_arr.ravel() if len(np.unique(t_arr)) == 2 else None,
        )
        xtr = torch.as_tensor(x_arr[idx_train], device=device)
        ytr = torch.as_tensor(y_arr[idx_train], device=device)
        ttr = torch.as_tensor(t_arr[idx_train], device=device)
        xva = torch.as_tensor(x_arr[idx_val], device=device)
        yva = torch.as_tensor(y_arr[idx_val], device=device)
        tva = torch.as_tensor(t_arr[idx_val], device=device)
    loader = DataLoader(TensorDataset(xtr, ytr, ttr), batch_size=cfg.batch_size, shuffle=True)
    model = ShiDragonNetModule(
        x_arr.shape[1],
        dragonnet=(cfg.kind == "dragonnet"),
        trunk_width=cfg.trunk_width,
        head_width=cfg.head_width,
    ).to(device)
    _train_phase(
        model,
        loader,
        (xva, yva, tva),
        torch.optim.Adam(model.parameters(), lr=cfg.lr_adam),
        epochs=cfg.epochs_adam,
        patience=cfg.patience_adam,
        cfg=cfg,
    )
    _train_phase(
        model,
        loader,
        (xva, yva, tva),
        torch.optim.SGD(model.parameters(), lr=cfg.lr_sgd, momentum=0.9, nesterov=True),
        epochs=cfg.epochs_sgd,
        patience=cfg.patience_sgd,
        cfg=cfg,
    )
    model.eval()
    with torch.no_grad():
        xe = torch.as_tensor(np.asarray(x_eval, dtype=np.float32), device=device)
        y0s, y1s, g, _ = model(xe)
    y0 = y_scaler.inverse_transform(y0s.cpu().numpy()).ravel()
    y1 = y_scaler.inverse_transform(y1s.cpu().numpy()).ravel()
    return {
        "tau": y1 - y0,
        "mu0": y0,
        "mu1": y1,
        "propensity": g.cpu().numpy().ravel(),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }
