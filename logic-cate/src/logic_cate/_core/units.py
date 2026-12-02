"""§3.1–3.4 named units: forward semantics *together with* their R\\L formula.

Each unit exposes:

* ``forward(x)`` — the activation, in [0,1], as a differentiable tensor op.
* ``compile()`` — a :class:`~riesz_mv.formula.FormulaDAG` whose ``denote`` equals
  ``forward`` on [0,1]ⁿ (per-unit verification of I1 / Theorem 3.7).

The atom's ``compile`` is the constructive Lemma 3.5 compilation of a clipped
affine unit ``σ01(wᵀx + b)``; the other three units have the directly-readable
formulas from §3.1–3.3.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from . import gates
from .formula import FormulaDAG, Node


class Literal(nn.Module):
    """§3.1 soft-polarity literal ``L_λ(x) = λx + (1-λ)(1-x)``.

    Formula ``∇_λ x ⊕ ∇_{1-λ} ¬x``; the ⊕ truncation is provably inactive
    (the convex combination is ≤ 1 identically), so the formula is exact. At
    ``λ ∈ {0,1}`` this is a crisp literal; intermediate λ is a polarity mixture.
    One λ per input coordinate.
    """

    def __init__(self, n_features: int, lam_init: float = 0.5):
        super().__init__()
        self.lam = nn.Parameter(torch.full((n_features,), float(lam_init)))

    def forward(self, x: Tensor) -> Tensor:
        lam = gates.val_clamp(self.lam, 0.0, 1.0)
        return lam * x + (1.0 - lam) * (1.0 - x)

    def build_nodes(self, inputs: list[Node] | None = None) -> list[Node]:
        """One literal node per coordinate over the given input nodes.

        ``inputs[i]`` defaults to ``Node.var(i)``. Returned node i is
        ``∇_λ inputs[i] ⊕ ∇_{1-λ} ¬inputs[i]``.
        """
        lam = gates.val_clamp(self.lam, 0.0, 1.0).detach().tolist()
        if inputs is None:
            inputs = [Node.var(i) for i in range(len(lam))]
        out = []
        for li, xi in zip(lam, inputs):
            out.append(Node.osum([Node.dil(li, xi), Node.dil(1.0 - li, Node.neg(xi))]))
        return out

    def compile(self) -> list[FormulaDAG]:
        """One formula per coordinate: ``∇_λ x_i ⊕ ∇_{1-λ} ¬x_i``."""
        n = self.lam.numel()
        return [FormulaDAG(node, n) for node in self.build_nodes()]


class RieszAnd(nn.Module):
    """§3.2 weighted conjunction ``AND_w(x) = max(0, 1 - Σ w_i (1 - x_i))``, ``w_i ≥ 0``.

    Formula (case ``w_i ∈ [0,1]``): ``⊙_i ¬∇_{w_i}(¬x_i)``. General weights
    ``w_i = k_i + ρ_i`` (``k_i ∈ ℕ``, ``ρ_i ∈ [0,1)``) replace the i-th weighted
    literal by ``¬((¬x_i)^{⊕k_i} ⊕ ∇_{ρ_i}(¬x_i))``; the inner ⊕-truncation is
    harmless (when it binds, the conjunction is already 0 on both sides).
    """

    def __init__(self, n_features: int, w_init: float | None = None,
                 straight_through: bool = False):
        super().__init__()
        if w_init is None:
            # §6 dead-zone mitigation: init in the active region, w_i ≈ c/n, c∈[0.5,1]
            w_init = 0.75 / n_features
        self.w_raw = nn.Parameter(torch.full((n_features,), float(w_init)))
        # §6 train-time leak: transparent clamp so a saturated clause still gets
        # gradient. Forward values are identical to the hard clamp.
        self.straight_through = straight_through

    @property
    def w(self) -> Tensor:
        """Nonnegative weights (projection onto ℝ₊)."""
        return torch.relu(self.w_raw)

    def forward(self, x: Tensor) -> Tensor:
        t = 1.0 - (self.w * (1.0 - x)).sum(-1)
        return gates.val_clamp(t, 0.0, 1.0) if self.straight_through else t.clamp(0.0, 1.0)

    def build_node(self, inputs: list[Node] | None = None) -> Node:
        """Build ``⊙_i ¬∇_{w_i}(¬inputs_i)`` over the given input nodes.

        ``inputs[i]`` defaults to ``Node.var(i)``. General weights ``w_i ≥ 1``
        expand the i-th weighted literal via the ⊕-power as in the docstring.
        """
        w = self.w.detach().tolist()
        if inputs is None:
            inputs = [Node.var(i) for i in range(len(w))]
        literals = []
        for wi, xi in zip(w, inputs):
            nxi = Node.neg(xi)  # ¬inputs_i
            k = int(math.floor(wi))
            rho = wi - k
            terms: list[Node] = []
            if k > 0:
                terms.extend([nxi] * k)  # (¬x_i)^{⊕k}
            if rho > 0.0 or not terms:
                terms.append(Node.dil(rho, nxi))
            inner = terms[0] if len(terms) == 1 else Node.osum(terms)
            literals.append(Node.neg(inner))  # ¬( … )
        return literals[0] if len(literals) == 1 else Node.oprod(literals)

    def compile(self) -> FormulaDAG:
        return FormulaDAG(self.build_node(), self.w.numel())


class SignedRieszAnd(nn.Module):
    """Signed weighted conjunction — polarity is the *sign* of the weight, no λ layer.

    ``AND_w(x) = max(0, 1 - [ Σ_{w_i≥0} w_i (1 - x_i) + Σ_{w_i<0} |w_i| x_i ])``

    This is exactly the production wLL ``LukasiewiczChannelAndBlock`` forward
    (``blocks.py``: ``(1-x)·w⁺ + x·|w⁻|``), with the explicit-negation sign split.
    A positive weight asserts ``x_i``; a negative weight asserts ``¬x_i``; a weight
    near 0 is a pruned predicate. This is the "Gaussian-and-prune" parameterization:
    sign = polarity, magnitude = strength, ~0 = pruned — so a small-σ zero-mean
    Gaussian init starts every predicate quiet and lets signal grow weights outward.

    Compile (per coordinate i, with ``a_i = |w_i|``):
        w_i ≥ 0 → conjunct ``¬∇_{a_i}(¬x_i)``   (penalize low x_i  → assert x_i)
        w_i < 0 → conjunct ``¬∇_{a_i}( x_i)``    (penalize high x_i → assert ¬x_i)
    General ``a_i ≥ 1`` expands the dilation via the ⊕-power (as in :class:`RieszAnd`).
    """

    def __init__(self, n_features: int, straight_through: bool = False):
        super().__init__()
        # signed weights; initialized by the classifier (small-σ Gaussian)
        self.w = nn.Parameter(torch.zeros(n_features))
        self.straight_through = straight_through

    def forward(self, x: Tensor) -> Tensor:
        w = self.w
        sign_pos = (w >= 0).float()
        a = w.abs()
        pos = (a * sign_pos * (1.0 - x)).sum(-1)
        neg = (a * (1.0 - sign_pos) * x).sum(-1)
        t = 1.0 - (pos + neg)
        return gates.val_clamp(t, 0.0, 1.0) if self.straight_through else t.clamp(0.0, 1.0)

    def build_node(self, inputs: list[Node] | None = None) -> Node:
        w = self.w.detach().tolist()
        if inputs is None:
            inputs = [Node.var(i) for i in range(len(w))]
        literals = []
        for wi, xi in zip(w, inputs):
            ai = abs(wi)
            # ¬sense_i : ¬x_i for positive weight, x_i for negative weight
            base = Node.neg(xi) if wi >= 0 else xi
            k = int(math.floor(ai))
            rho = ai - k
            terms: list[Node] = []
            if k > 0:
                terms.extend([base] * k)
            if rho > 0.0 or not terms:
                terms.append(Node.dil(rho, base))
            inner = terms[0] if len(terms) == 1 else Node.osum(terms)
            literals.append(Node.neg(inner))  # ¬∇_{a_i}(¬sense_i)
        return literals[0] if len(literals) == 1 else Node.oprod(literals)

    def compile(self) -> FormulaDAG:
        return FormulaDAG(self.build_node(), self.w.numel())


class RieszOr(nn.Module):
    """§3.3 weighted disjunction ``OR_w(x) = min(1, Σ w_i x_i)``, ``w_i ≥ 0``.

    Formula (case ``w_i ∈ [0,1]``): ``⊕_i ∇_{w_i} x_i``. General weights via
    ``x_i^{⊕k_i} ⊕ ∇_{ρ_i} x_i`` as in :class:`RieszAnd`.
    """

    def __init__(self, n_features: int, w_init: float | None = None,
                 straight_through: bool = False):
        super().__init__()
        if w_init is None:
            w_init = 1.0 / n_features  # §6: OR weights ≈ 1/k
        self.w_raw = nn.Parameter(torch.full((n_features,), float(w_init)))
        self.straight_through = straight_through

    @property
    def w(self) -> Tensor:
        return torch.relu(self.w_raw)

    def forward(self, x: Tensor) -> Tensor:
        t = (self.w * x).sum(-1)
        return gates.val_clamp(t, 0.0, 1.0) if self.straight_through else t.clamp(0.0, 1.0)

    def build_node(self, inputs: list[Node] | None = None) -> Node:
        """Build ``⊕_i ∇_{w_i} inputs_i`` over the given input nodes.

        ``inputs[i]`` defaults to ``Node.var(i)``; general weights via the
        ⊕-power as in :class:`RieszAnd`.
        """
        w = self.w.detach().tolist()
        if inputs is None:
            inputs = [Node.var(i) for i in range(len(w))]
        terms_top: list[Node] = []
        for wi, xi in zip(w, inputs):
            k = int(math.floor(wi))
            rho = wi - k
            parts: list[Node] = []
            if k > 0:
                parts.extend([xi] * k)
            if rho > 0.0 or not parts:
                parts.append(Node.dil(rho, xi))
            terms_top.append(parts[0] if len(parts) == 1 else Node.osum(parts))
        return terms_top[0] if len(terms_top) == 1 else Node.osum(terms_top)

    def compile(self) -> FormulaDAG:
        return FormulaDAG(self.build_node(), self.w.numel())


class RieszMcNaughtonAtom(nn.Module):
    """§3.4 hard-sigmoid atom ``ρ_{w,b}(x) = σ01(wᵀx + b)``, ``w ∈ ℝⁿ``, ``b ∈ ℝ``.

    ``compile`` is the constructive Lemma 3.5 compilation. With
    ``M = max(1, ⌈Σ|w_i| + |b|⌉)`` and ``w = w⁺ - w⁻``, ``b = b⁺ - b⁻``:

        P(x) = ⊕_i ∇_{w_i⁺/M} x_i  ⊕  ∇_{b⁺/M} 1
        N(x) = ⊕_i ∇_{w_i⁻/M} x_i  ⊕  ∇_{b⁻/M} 1
        D(x) = P(x) ⊖ N(x)
        Φ    = D^{⊕M}

    Then ``⟦Φ⟧ = ρ_{w,b}`` exactly on [0,1]ⁿ. The /M scaling guarantees no
    truncation inside P or N, so ``D = σ01((wᵀx+b)/M)`` and ``D^{⊕M}`` undoes the
    scale: ``min(1, M·D) = σ01(wᵀx+b)``.
    """

    def __init__(self, n_features: int, w_init: float = 0.1, b_init: float = 0.0):
        super().__init__()
        self.w = nn.Parameter(torch.empty(n_features).uniform_(-w_init, w_init))
        self.b = nn.Parameter(torch.tensor(float(b_init)))

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.w + self.b).clamp(min=0.0, max=1.0)

    def build_node(self, inputs: list[Node] | None = None) -> Node:
        """Build the compiled atom over raw variables or supplied subformulas."""

        w = self.w.detach()
        b = float(self.b.detach())
        n = w.numel()
        if inputs is None:
            inputs = [Node.var(i) for i in range(n)]
        if len(inputs) != n:
            raise ValueError("inputs must match the atom's feature count")

        M = max(1, math.ceil(float(w.abs().sum()) + abs(b)))
        w_pos = torch.relu(w).tolist()
        w_neg = torch.relu(-w).tolist()
        b_pos = max(b, 0.0)
        b_neg = max(-b, 0.0)

        def affine(weights_scaled: list[float], bias_scaled: float) -> Node:
            terms: list[Node] = [
                Node.dil(wi / M, inputs[i]) for i, wi in enumerate(weights_scaled)
            ]
            # ∇_{bias/M} 1  is the constant (bias/M); represent as a CONST leaf
            terms.append(Node.constant(bias_scaled / M))
            return Node.osum(terms)

        P = affine(w_pos, b_pos)
        N = affine(w_neg, b_neg)
        # D = P ⊖ N = P ⊙ ¬N = max(0, P - N)
        D = Node.oprod([P, Node.neg(N)])
        # Φ = D^{⊕M} = min(1, M·D); represent the ⊕-power as an M-fold ⊕ of D
        # (shared child D, so the DAG stays O(n) wide with one shared node).
        return D if M == 1 else Node.osum([D] * M)

    def compile(self) -> FormulaDAG:
        return FormulaDAG(self.build_node(), self.w.numel())


__all__ = ["Literal", "RieszAnd", "RieszOr", "RieszMcNaughtonAtom"]
