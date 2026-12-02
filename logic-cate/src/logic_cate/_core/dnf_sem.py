"""Supervised RMV-DNF mechanism learning for one binary BN variable.

This module deliberately does only the first causal-network integration step:
fit one genuine :class:`LearnableMaskDNFBlock` to one dependent variable using
all supplied predictors, then expose the exact hardened clause logic. It does
not infer edge directions or assemble a DAG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .network import LearnableMaskDNFBlock


@dataclass(frozen=True)
class DNFClauseReadout:
    """One hardened RMV conjunction and its contribution to the OR head."""

    clause: int
    head_weight: float
    predicates: tuple[int, ...]
    predicate_weights: tuple[float, ...]


@dataclass(frozen=True)
class RMVDNFNodeResult:
    """Fitted block, validation diagnostics, and exact hardened clauses."""

    block: LearnableMaskDNFBlock
    initial_predicates: tuple[tuple[int, ...], ...]
    clauses: tuple[DNFClauseReadout, ...]
    train_auc: float
    validation_auc: float
    validation_average_precision: float
    validation_bce: float
    validation_mse: float
    restarts_used: int
    n_parameters: int
    compiled_nodes: int
    compile_max_error: float

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        device = next(self.block.parameters()).device
        tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
        with torch.no_grad():
            return self.block(tensor)[:, 0].cpu().numpy()


def _auc(target: np.ndarray, probability: np.ndarray) -> float:
    if np.unique(target).size < 2:
        return 0.5
    return float(roc_auc_score(target, probability))


def _bce(
    target: np.ndarray,
    probability: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    p = np.clip(probability, 1e-6, 1.0 - 1e-6)
    losses = -(target * np.log(p) + (1.0 - target) * np.log1p(-p))
    if sample_weight is None:
        return float(np.mean(losses))
    return float(np.average(losses, weights=sample_weight))


def _mse(
    target: np.ndarray,
    prediction: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    losses = (np.asarray(target, dtype=float) - np.asarray(prediction, dtype=float)) ** 2
    if sample_weight is None:
        return float(np.mean(losses))
    return float(np.average(losses, weights=sample_weight))


def _initialize_block(
    block: LearnableMaskDNFBlock,
    *,
    seed: int,
    selection_prior: np.ndarray | None = None,
    selection_prior_strength: float = 1.0,
) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        block.sel_logits.normal_(0.0, 0.3)
        if selection_prior is not None:
            prior = torch.as_tensor(
                selection_prior,
                dtype=block.sel_logits.dtype,
                device=block.sel_logits.device,
            )
            if prior.ndim == 1:
                prior = prior.unsqueeze(0)
            block.sel_logits.add_(selection_prior_strength * prior)
        for clause in block.clauses:
            clause.w.uniform_(-1.0 / block.k, 1.0 / block.k)
        for head in block.heads:
            head.w_raw.uniform_(
                0.5 / block.n_clauses,
                1.5 / block.n_clauses,
            )
        block.project_logic_constraints_()


def _read_clauses(
    block: LearnableMaskDNFBlock,
) -> tuple[DNFClauseReadout, ...]:
    masks = block.hard_mask().detach().cpu().numpy()
    head = block.heads[0].w.detach().cpu().numpy()
    output: list[DNFClauseReadout] = []
    for clause_index, predictors in enumerate(masks):
        weights = (
            block.effective_clause_weights(clause_index)
            .detach()
            .cpu()
            .numpy()[predictors]
        )
        output.append(
            DNFClauseReadout(
                clause=clause_index,
                head_weight=float(head[clause_index]),
                predicates=tuple(int(index) for index in predictors),
                predicate_weights=tuple(float(weight) for weight in weights),
            )
        )
    return tuple(output)


def fit_rmv_dnf_node(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    n_clauses: int = 8,
    predicates_per_clause: int = 2,
    epochs: int = 300,
    batch_size: int = 256,
    learning_rate: float = 0.003,
    weight_decay: float = 1e-4,
    l1_weight: float = 1e-4,
    load_balance_weight: float = 0.01,
    selection_temperature: float = 0.5,
    max_restarts: int = 4,
    validation_interval: int = 10,
    patience: int = 80,
    class_balanced: bool = True,
    objective: Literal["bce", "mse"] = "bce",
    selection_metric: Literal["auc", "bce", "mse", "transport"] = "auc",
    sample_weight: np.ndarray | None = None,
    validation_sample_weight: np.ndarray | None = None,
    transport_weights: np.ndarray | None = None,
    validation_transport_weights: np.ndarray | None = None,
    transport_penalty_weight: float = 0.0,
    allow_soft_targets: bool = False,
    allow_continuous_predictors: bool = False,
    selection_prior: np.ndarray | None = None,
    selection_prior_strength: float = 1.0,
    required_literals: np.ndarray | None = None,
    forbidden_literals: np.ndarray | None = None,
    literal_polarities: np.ndarray | None = None,
    expert_min_weight: float = 1e-3,
    clause_dropout: float = 0.0,
    seed: int = 0,
    device: str = "cpu",
) -> RMVDNFNodeResult:
    """Fit a genuine learnable-mask RMV-DNF block for one binary target.

    Expert masks have shape ``(n_clauses, n_features)``. Required and forbidden
    literals constrain the hard clause masks; polarity values ``-1`` and ``+1``
    additionally constrain the sign of a required literal throughout fitting
    and exact compilation.
    """

    training_device = torch.device(device)
    if training_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"RMV-DNF requested device={device!r}, but CUDA is unavailable")
    train = np.asarray(x_train, dtype=np.float32)
    validation = np.asarray(x_validation, dtype=np.float32)
    target = np.asarray(y_train, dtype=np.float32).reshape(-1)
    validation_target = np.asarray(y_validation, dtype=np.float32).reshape(-1)
    if train.ndim != 2 or validation.ndim != 2:
        raise ValueError("predictors must be matrices")
    if train.shape[1] != validation.shape[1]:
        raise ValueError("train and validation feature counts differ")
    if len(target) != len(train) or len(validation_target) != len(validation):
        raise ValueError("predictor and target row counts differ")
    if allow_continuous_predictors:
        if (
            not np.isfinite(train).all()
            or not np.isfinite(validation).all()
            or np.any((train < 0) | (train > 1))
            or np.any((validation < 0) | (validation > 1))
        ):
            raise ValueError("continuous predictors must be finite and lie in [0, 1]")
    elif np.any((train != 0) & (train != 1)) or np.any(
        (validation != 0) & (validation != 1)
    ):
        raise ValueError("the initial BN learner requires binary predictors")
    if not np.isfinite(target).all() or not np.isfinite(validation_target).all():
        raise ValueError("targets must be finite")
    target_is_binary = not (
        np.any((target != 0) & (target != 1))
        or np.any(
            (validation_target != 0) & (validation_target != 1)
        )
    )
    if objective not in {"bce", "mse"}:
        raise ValueError("objective must be 'bce' or 'mse'")
    if objective == "bce" and not target_is_binary:
        if not allow_soft_targets:
            raise ValueError("the target must be binary")
        if np.any((target < 0) | (target > 1)) or np.any(
            (validation_target < 0) | (validation_target > 1)
        ):
            raise ValueError("BCE soft targets must lie in [0, 1]")
    if not 1 <= predicates_per_clause <= train.shape[1]:
        raise ValueError("predicates_per_clause must match the feature count")
    if n_clauses < 1 or epochs < 1 or max_restarts < 1:
        raise ValueError("clauses, epochs, and restarts must be positive")
    prior = None if selection_prior is None else np.asarray(selection_prior, dtype=np.float32)
    if prior is not None and prior.shape not in {
        (train.shape[1],),
        (n_clauses, train.shape[1]),
    }:
        raise ValueError(
            "selection_prior must match either the feature count or the clause-feature shape"
        )
    if selection_prior_strength < 0:
        raise ValueError("selection_prior_strength must be nonnegative")
    constraint_shape = (n_clauses, train.shape[1])
    required = (
        None
        if required_literals is None
        else np.asarray(required_literals, dtype=bool)
    )
    forbidden = (
        None
        if forbidden_literals is None
        else np.asarray(forbidden_literals, dtype=bool)
    )
    polarities = (
        None
        if literal_polarities is None
        else np.asarray(literal_polarities, dtype=np.int8)
    )
    for name, constraint in (
        ("required_literals", required),
        ("forbidden_literals", forbidden),
        ("literal_polarities", polarities),
    ):
        if constraint is not None and constraint.shape != constraint_shape:
            raise ValueError(f"{name} must have shape {constraint_shape}")
    if selection_metric not in {"auc", "bce", "mse", "transport"}:
        raise ValueError("selection_metric must be 'auc', 'bce', 'mse', or 'transport'")
    if class_balanced and (not target_is_binary or objective != "bce"):
        raise ValueError("class balancing is available only for binary BCE targets")
    if selection_metric == "auc" and not target_is_binary:
        raise ValueError("AUC selection requires a binary target")
    if selection_metric == "bce" and (
        np.any((target < 0) | (target > 1))
        or np.any((validation_target < 0) | (validation_target > 1))
    ):
        raise ValueError("BCE selection requires targets in [0, 1]")
    if transport_penalty_weight < 0:
        raise ValueError("transport_penalty_weight must be nonnegative")
    train_weight = (
        np.ones(len(train), dtype=np.float32)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float32).reshape(-1)
    )
    validation_weight = (
        np.ones(len(validation), dtype=np.float32)
        if validation_sample_weight is None
        else np.asarray(
            validation_sample_weight,
            dtype=np.float32,
        ).reshape(-1)
    )
    if train_weight.shape != (len(train),) or validation_weight.shape != (
        len(validation),
    ):
        raise ValueError("sample weights must match their predictor rows")
    if (
        np.any(train_weight < 0)
        or np.any(validation_weight < 0)
        or train_weight.sum() <= 0
        or validation_weight.sum() <= 0
    ):
        raise ValueError("sample weights must be nonnegative with positive mass")
    train_transport = None if transport_weights is None else np.asarray(
        transport_weights, dtype=np.float32
    )
    validation_transport = (
        None
        if validation_transport_weights is None
        else np.asarray(validation_transport_weights, dtype=np.float32)
    )
    if (train_transport is None) != (validation_transport is None):
        raise ValueError("train and validation transport weights must be supplied together")
    if train_transport is not None:
        if train_transport.ndim == 1:
            train_transport = train_transport[:, None]
        if validation_transport.ndim == 1:
            validation_transport = validation_transport[:, None]
        if (
            train_transport.shape[0] != len(train)
            or validation_transport.shape[0] != len(validation)
            or train_transport.shape[1] != validation_transport.shape[1]
        ):
            raise ValueError("transport weights must match rows and target populations")
        if (
            not np.isfinite(train_transport).all()
            or not np.isfinite(validation_transport).all()
            or np.any(train_transport < 0)
            or np.any(validation_transport < 0)
            or np.any(train_transport.sum(axis=0) <= 0)
            or np.any(validation_transport.sum(axis=0) <= 0)
        ):
            raise ValueError("transport weights must be finite, nonnegative, and nonempty")
    if (transport_penalty_weight > 0 or selection_metric == "transport") and train_transport is None:
        raise ValueError("transport objective requires transport weights")

    train_tensor = torch.as_tensor(train, dtype=torch.float32, device=training_device)
    target_tensor = torch.as_tensor(
        target[:, None], dtype=torch.float32, device=training_device
    )
    validation_tensor = torch.as_tensor(
        validation, dtype=torch.float32, device=training_device
    )
    validation_target_tensor = torch.as_tensor(
        validation_target[:, None],
        dtype=torch.float32,
        device=training_device,
    )
    train_weight_tensor = torch.as_tensor(
        train_weight[:, None],
        dtype=torch.float32,
        device=training_device,
    )
    train_transport_tensor = (
        None
        if train_transport is None
        else torch.as_tensor(
            train_transport, dtype=torch.float32, device=training_device
        )
    )
    positives = float(target.sum())
    negatives = float(len(target) - positives)
    positive_weight = (
        negatives / max(positives, 1.0) if class_balanced else 1.0
    )
    positive_weight_tensor = torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=training_device,
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_validation_auc = -np.inf
    best_selection_score = -np.inf
    best_train_auc = 0.5
    best_validation_ap = 0.0
    best_validation_bce = np.inf
    best_validation_mse = np.inf
    best_initial_predicates: tuple[tuple[int, ...], ...] | None = None
    restarts_used = 0

    for restart in range(max_restarts):
        restart_seed = seed + 1000 * restart
        block = LearnableMaskDNFBlock(
            train.shape[1],
            n_clauses,
            k=predicates_per_clause,
            n_outputs=1,
            straight_through=True,
            tau_sel=selection_temperature,
            required_literals=required,
            forbidden_literals=forbidden,
            literal_polarities=polarities,
            expert_min_weight=expert_min_weight,
            clause_dropout=clause_dropout,
        ).to(training_device)
        _initialize_block(
            block,
            seed=restart_seed,
            selection_prior=prior,
            selection_prior_strength=selection_prior_strength,
        )
        initial_predicates = tuple(
            tuple(int(index) for index in row)
            for row in block.hard_mask().detach().cpu().numpy()
        )
        block.soften()
        block.train()
        optimizer = torch.optim.AdamW(
            block.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        generator = torch.Generator(device=training_device).manual_seed(restart_seed)
        restart_best_score = -np.inf
        epochs_without_improvement = 0

        for epoch in range(epochs):
            permutation = torch.randperm(
                len(train_tensor), generator=generator, device=training_device
            )
            for start in range(0, len(train_tensor), batch_size):
                indices = permutation[start : start + batch_size]
                optimizer.zero_grad()
                if objective == "bce":
                    logits = block.logits(train_tensor[indices])
                    row_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits,
                        target_tensor[indices],
                        pos_weight=positive_weight_tensor,
                        reduction="none",
                    )
                else:
                    probability = block(train_tensor[indices])
                    row_loss = (probability - target_tensor[indices]).square()
                batch_weight = train_weight_tensor[indices]
                loss = (row_loss * batch_weight).sum() / batch_weight.sum()
                if transport_penalty_weight and train_transport_tensor is not None:
                    probability = (
                        torch.sigmoid(logits)
                        if objective == "bce"
                        else block(train_tensor[indices])
                    )
                    group_weight = (
                        train_transport_tensor[indices] * batch_weight
                    )
                    moment = (
                        group_weight * (target_tensor[indices] - probability)
                    ).sum(dim=0) / group_weight.sum(dim=0).clamp_min(1e-8)
                    loss = loss + transport_penalty_weight * moment.square().mean()
                l1 = sum(
                    clause.w.abs().sum() for clause in block.clauses
                ) + sum(head.w.abs().sum() for head in block.heads)
                loss = (
                    loss
                    + l1_weight * l1
                    + load_balance_weight * block.load_balance_penalty()
                )
                loss.backward()
                optimizer.step()
                block.project_logic_constraints_()

            if (epoch + 1) % validation_interval:
                continue
            block.eval()
            with torch.no_grad():
                validation_probability = (
                    block(validation_tensor)[:, 0].cpu().numpy()
                )
            validation_auc = (
                _auc(validation_target, validation_probability)
                if target_is_binary
                else float("nan")
            )
            validation_bce = _bce(
                validation_target,
                validation_probability,
                validation_weight,
            ) if np.all((validation_target >= 0) & (validation_target <= 1)) else float("nan")
            validation_mse = _mse(
                validation_target,
                validation_probability,
                validation_weight,
            )
            if selection_metric == "auc":
                selection_score = validation_auc
            elif selection_metric == "bce":
                selection_score = -validation_bce
            elif selection_metric == "mse":
                selection_score = -validation_mse
            else:
                assert validation_transport is not None
                group_weight = validation_transport * validation_weight[:, None]
                residual = validation_target - validation_probability
                moment = (group_weight * residual[:, None]).sum(axis=0) / np.maximum(
                    group_weight.sum(axis=0), 1e-8
                )
                selection_score = -float(np.mean(np.abs(moment)))
            if selection_score > restart_best_score + 1e-5:
                restart_best_score = selection_score
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += validation_interval
            # Patience uses a minimum improvement above; checkpoint selection must
            # retain the best evaluated score even when outcome scaling makes
            # improvements smaller than that stopping tolerance.
            if selection_score > best_selection_score:
                with torch.no_grad():
                    train_probability = (
                        block(train_tensor)[:, 0].cpu().numpy()
                    )
                best_selection_score = selection_score
                best_validation_auc = validation_auc
                best_train_auc = (
                    _auc(target, train_probability)
                    if target_is_binary
                    else float("nan")
                )
                best_validation_ap = (
                    float(
                        average_precision_score(
                            validation_target,
                            validation_probability,
                        )
                    )
                    if target_is_binary
                    else float("nan")
                )
                best_validation_bce = validation_bce
                best_validation_mse = validation_mse
                best_state = {
                    name: value.detach().clone()
                    for name, value in block.state_dict().items()
                }
                best_initial_predicates = initial_predicates
            block.train()
            if epochs_without_improvement >= patience:
                break
        restarts_used = restart + 1

    if best_state is None or best_initial_predicates is None:
        raise RuntimeError("RMV-DNF training did not produce a model")
    final_block = LearnableMaskDNFBlock(
        train.shape[1],
        n_clauses,
        k=predicates_per_clause,
        n_outputs=1,
        straight_through=False,
        tau_sel=selection_temperature,
        required_literals=required,
        forbidden_literals=forbidden,
        literal_polarities=polarities,
        expert_min_weight=expert_min_weight,
        clause_dropout=clause_dropout,
    ).to(training_device)
    final_block.load_state_dict(best_state)
    final_block.harden()
    final_block.eval()
    compiled = final_block.compile()[0]
    with torch.no_grad():
        forward = final_block(validation_tensor)[:, 0]
        denotation = compiled.denote(validation_tensor)
    return RMVDNFNodeResult(
        block=final_block,
        initial_predicates=best_initial_predicates,
        clauses=_read_clauses(final_block),
        train_auc=best_train_auc,
        validation_auc=float(best_validation_auc),
        validation_average_precision=best_validation_ap,
        validation_bce=best_validation_bce,
        validation_mse=best_validation_mse,
        restarts_used=restarts_used,
        n_parameters=sum(
            parameter.numel() for parameter in final_block.parameters()
        ),
        compiled_nodes=compiled.size(),
        compile_max_error=float(torch.max(torch.abs(forward - denotation))),
    )


__all__ = [
    "DNFClauseReadout",
    "RMVDNFNodeResult",
    "fit_rmv_dnf_node",
]
