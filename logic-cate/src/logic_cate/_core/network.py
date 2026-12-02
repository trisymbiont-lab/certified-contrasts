"""Hard top-k learnable Riesz-Lukasiewicz DNF block."""
from __future__ import annotations
import torch
from torch import Tensor, nn
from . import gates
from .formula import FormulaDAG, Node
from .units import SignedRieszAnd, RieszOr

class LearnableMaskDNFBlock(nn.Module):
    """DNF block where each clause *learns* which ``k`` predicates it selects.

    Motivation (see `experiments/QUARANTINE.md`): static smart selection (MIC)
    *hurt* — it collapsed every clause onto the same high-signal predicates and
    killed the DNF's coverage diversity. The Bandit NRN's real edge is *online,
    diversity-preserving* selection. This block makes selection a trained,
    differentiable parameter (so it adapts) and pairs it with a load-balancing
    penalty (so it stays diverse) — keeping selection *inside* the logic rather
    than delegating to a separate controller.

    Selection is **straight-through hard top-k** (no λ layer):

        forward:  m = 1 on each clause's top-k logits, 0 elsewhere  (exact 0/1)
        backward: gradient flows as if m = σ((logit_i − θ_c)/τ_sel), θ_c = kth logit

    The forward mask is *always* the exact hard top-k, so the trained model and the
    deployed/compiled model are the **same function at every step** — soft↔hard gap
    is zero by construction, not by annealing. (Earlier soft-relaxation gates had a
    train/deploy set-swap; this removes that class of bug entirely.) ``τ_sel`` now
    only shapes the straight-through *gradient*, not the forward, and a diversity
    penalty on the soft gate can't perturb the forward.

    Weights: signed (a :class:`SignedRieszAnd` over all d inputs) — sign =
    polarity, magnitude = strength, ~0 = pruned. Initialized by the classifier in
    the *active band* (bounded, ~1/k magnitude), not zero-mean Gaussian: the band
    is a tight magnitude target, not a spread (lesson from the dense-AND wall).

    Each clause is a genuine k-predicate signed AND, so it compiles exactly (I1) at
    all times. :meth:`harden` / :meth:`soften` only toggle whether the
    straight-through gradient is attached (eval vs train); the forward value is
    identical either way.

    ``required_literals`` and ``forbidden_literals`` constrain clause membership
    with Boolean ``(n_clauses, n_features)`` masks. ``literal_polarities`` can
    lock required literals to negative (``-1``) or positive (``+1``) polarity;
    these weights are projected after optimization and interpreted through
    :meth:`effective_clause_weights` during forward and compilation.
    """

    def __init__(self, n_features: int, n_clauses: int, k: int, n_outputs: int = 1,
                 straight_through: bool = True, tau_sel: float = 1.0,
                 required_literals: Tensor | None = None,
                 forbidden_literals: Tensor | None = None,
                 literal_polarities: Tensor | None = None,
                 expert_min_weight: float = 1e-3,
                 clause_dropout: float = 0.0):
        super().__init__()
        assert 1 <= k <= n_features
        self.n_features = n_features
        self.n_clauses = n_clauses
        self.k = k
        self.n_outputs = n_outputs
        self.tau_sel = tau_sel
        if not 0.0 <= clause_dropout < 1.0:
            raise ValueError("clause_dropout must lie in [0, 1)")
        self.clause_dropout = float(clause_dropout)
        if expert_min_weight <= 0:
            raise ValueError("expert_min_weight must be positive")
        self.expert_min_weight = float(expert_min_weight)
        self._hard = False  # deploy mode flag

        shape = (n_clauses, n_features)
        required = torch.zeros(shape, dtype=torch.bool) if required_literals is None \
            else torch.as_tensor(required_literals, dtype=torch.bool).clone()
        forbidden = torch.zeros(shape, dtype=torch.bool) if forbidden_literals is None \
            else torch.as_tensor(forbidden_literals, dtype=torch.bool).clone()
        polarities = torch.zeros(shape, dtype=torch.int8) if literal_polarities is None \
            else torch.as_tensor(literal_polarities, dtype=torch.int8).clone()
        if required.shape != shape or forbidden.shape != shape or polarities.shape != shape:
            raise ValueError("expert literal constraints must have shape (n_clauses, n_features)")
        if torch.any(required & forbidden):
            raise ValueError("a literal cannot be both required and forbidden")
        if torch.any((polarities < -1) | (polarities > 1)):
            raise ValueError("literal polarities must be -1, 0, or +1")
        if torch.any((polarities != 0) & ~required):
            raise ValueError("a locked polarity must belong to a required literal")
        required_count = required.sum(dim=1)
        available_count = (~forbidden).sum(dim=1)
        if torch.any(required_count > k):
            raise ValueError("a clause cannot require more than k literals")
        if torch.any(available_count < k):
            raise ValueError("each clause must leave at least k non-forbidden literals")
        self.register_buffer("required_literals", required)
        self.register_buffer("forbidden_literals", forbidden)
        self.register_buffer("literal_polarities", polarities)

        self.sel_logits = nn.Parameter(torch.zeros(n_clauses, n_features))
        self.clauses = nn.ModuleList(
            [SignedRieszAnd(n_features, straight_through=straight_through)
             for _ in range(n_clauses)]
        )
        self.heads = nn.ModuleList(
            [RieszOr(n_clauses, straight_through=straight_through)
             for _ in range(n_outputs)]
        )

    def _constraint_key(self) -> tuple | None:
        # Versions detect normal in-place edits; identities detect device moves
        # and state-dict assignment. No GPU synchronization is needed.
        result = []
        for value in (self.required_literals, self.forbidden_literals, self.literal_polarities):
            try:
                version = value._version
            except RuntimeError:  # inference tensors have no version counter
                return None
            result.append((id(value), version))
        return tuple(result)

    def _ensure_constraint_cache(self) -> None:
        key = self._constraint_key()
        if key is None or key != getattr(self, '_constraint_signature', None):
            self._refresh_constraint_cache()

    def _cache_buffer(self, name: str, value: Tensor) -> None:
        if name in self._buffers:
            setattr(self, name, value)
        else:
            self.register_buffer(name, value, persistent=False)

    def _refresh_constraint_cache(self) -> None:
        """Cache fixed indices without adding fields to saved state dictionaries."""
        self._constraint_signature = self._constraint_key()
        self._constrained = bool(self.required_literals.any() or self.forbidden_literals.any())
        self._slots = []
        self._locked = []
        for c in range(self.n_clauses):
            required = torch.where(self.required_literals[c])[0]
            eligible = ~self.required_literals[c] & ~self.forbidden_literals[c]
            self._cache_buffer(f'_required_{c}', required)
            self._cache_buffer(f'_eligible_{c}', eligible)
            self._cache_buffer(f'_candidates_{c}', torch.where(eligible)[0])
            self._slots.append(self.k - len(required))
            positive = self.literal_polarities[c] > 0
            negative = self.literal_polarities[c] < 0
            self._cache_buffer(f'_positive_{c}', positive)
            self._cache_buffer(f'_negative_{c}', negative)
            self._locked.append((bool(positive.any()), bool(negative.any())))

    # -- mode + mask --------------------------------------------------------
    def harden(self) -> None:
        """Eval mode: pure hard mask, no straight-through grad attached."""
        self._hard = True

    def soften(self) -> None:
        """Train mode: hard forward + straight-through gradient to the logits."""
        self._hard = False

    def soft_gates(self) -> Tensor:
        """Threshold gates for STE gradients and the diversity penalty."""
        self._ensure_constraint_cache()
        if not self._constrained:
            kth = self.sel_logits.topk(self.k, dim=-1).values[:, -1:].detach()
            return torch.sigmoid((self.sel_logits - kth) / self.tau_sel)
        rows = []
        for c, slots in enumerate(self._slots):
            gate = torch.zeros_like(self.sel_logits[c])
            gate = torch.where(self.required_literals[c], torch.ones_like(gate), gate)
            if slots:
                eligible = getattr(self, f'_eligible_{c}')
                kth = self.sel_logits[c][eligible].topk(slots).values[-1].detach()
                soft = torch.sigmoid((self.sel_logits[c] - kth) / self.tau_sel)
                gate = torch.where(eligible, soft, gate)
            rows.append(gate)
        return torch.stack(rows)

    def hard_mask(self) -> Tensor:
        """Top-k indices, preserving required-literal and tie ordering."""
        self._ensure_constraint_cache()
        if not self._constrained:
            return self.sel_logits.topk(self.k, dim=-1).indices
        masks = []
        for c, slots in enumerate(self._slots):
            required = getattr(self, f'_required_{c}')
            if slots:
                candidates = getattr(self, f'_candidates_{c}')
                selected = candidates[self.sel_logits[c][candidates].topk(slots).indices]
                required = torch.cat((required, selected))
            masks.append(required)
        return torch.stack(masks)

    def effective_clause_weights(self, clause: int) -> Tensor:
        self._ensure_constraint_cache()
        if not any(self._locked[clause]):
            return self.clauses[clause].w
        weights = self.clauses[clause].w
        polarities = self.literal_polarities[clause]
        magnitude = weights.abs().clamp_min(self.expert_min_weight)
        return torch.where(polarities > 0, magnitude,
                           torch.where(polarities < 0, -magnitude, weights))

    @torch.no_grad()
    def project_logic_constraints_(self) -> None:
        self._ensure_constraint_cache()
        for c, (positive, negative) in enumerate(self._locked):
            weights = self.clauses[c].w
            if positive:
                mask = getattr(self, f'_positive_{c}')
                weights[mask] = weights[mask].abs().clamp_min(self.expert_min_weight)
            if negative:
                mask = getattr(self, f'_negative_{c}')
                weights[mask] = -weights[mask].abs().clamp_min(self.expert_min_weight)

    def gate_matrix(self) -> Tensor:
        """Per-predicate gate used in forward: **exact hard top-k**, always.

        Forward value is the 0/1 top-k indicator (so train == deploy == compile).
        In train mode (:meth:`soften`) a straight-through term attaches the
        threshold-gate gradient so the selection logits still learn; in eval mode
        (:meth:`harden`) the mask is detached. Either way the forward *value* is the
        same hard mask.
        """
        hard = torch.zeros_like(self.sel_logits)
        hard.scatter_(1, self.hard_mask(), 1.0)
        if self._hard:
            return hard
        soft = self.soft_gates()
        return hard + (soft - soft.detach())  # value = hard, grad = soft

    # -- forward ------------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        """Evaluate signed conjunctions as one affine matrix operation."""
        mask = self.gate_matrix()
        weights = torch.stack([self.effective_clause_weights(c) for c in range(self.n_clauses)])
        sign = (weights >= 0).to(weights.dtype)
        magnitude = weights.abs() * mask
        positive, negative = magnitude * sign, magnitude * (1-sign)
        # Preserve abs/sign subgradients, including at exactly zero weights.
        raw = x @ (positive-negative).T + (1-positive.sum(-1))
        flags = [clause.straight_through for clause in self.clauses]
        if all(flags):
            acts = gates.val_clamp(raw)
        elif not any(flags):
            acts = raw.clamp(0, 1)
        else:
            acts = torch.stack([gates.val_clamp(raw[:, c]) if flag else raw[:, c].clamp(0, 1)
                                for c, flag in enumerate(flags)], dim=-1)
        if self.clause_dropout and self.training and not self._hard:
            acts = torch.nn.functional.dropout(acts, p=self.clause_dropout, training=True)
        return torch.stack([head(acts) for head in self.heads], dim=-1)

    @staticmethod
    def _signed_and(
        unit: SignedRieszAnd,
        x: Tensor,
        gate: Tensor,
        weights: Tensor | None = None,
    ) -> Tensor:
        """SignedRieszAnd forward with a per-predicate gate folded into the weight."""
        from . import gates as _g

        # gate scales |w|, not w: (w·gate).abs() has zero gradient to the gate at
        # gate=0 (torch sgn(0)=0), which kills the straight-through recruitment
        # signal on exactly the unselected predicates it exists for
        weights = unit.w if weights is None else weights
        sign_pos = (weights >= 0).float()
        a = weights.abs() * gate
        pos = (a * sign_pos * (1.0 - x)).sum(-1)
        neg = (a * (1.0 - sign_pos) * x).sum(-1)
        t = 1.0 - (pos + neg)
        return _g.val_clamp(t, 0.0, 1.0) if unit.straight_through else t.clamp(0.0, 1.0)

    def logits(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        from . import gates

        p = gates.val_clamp(self.forward(x), eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)

    # -- anti-collapse ------------------------------------------------------
    def load_balance_penalty(self) -> Tensor:
        """Cross-clause load-balancing — the differentiable UCB-exploration analogue.

        Collapse = many clauses select the same predicates. We measure predicate
        *usage* = how much total soft-gate mass each predicate receives across
        clauses, normalized to a distribution, and penalize its deviation from
        uniform via negative entropy. Minimizing this spreads selection out, the
        gradient analogue of the bandit rewarding under-used predicates.
        """
        usage = self.soft_gates().sum(dim=0)  # (n_features,)
        p = usage / (usage.sum() + 1e-12)
        # negative entropy: minimized when p is uniform (max spread)
        return (p * (p + 1e-12).log()).sum()

    # NB: no cardinality penalty needed — straight-through top-k makes exactly k
    # predicates active per clause by construction, at every step.

    def set_straight_through(self, flag: bool) -> None:
        for c in self.clauses:
            c.straight_through = flag
        for h in self.heads:
            h.straight_through = flag

    # -- §3.6 compilation (deploy / hard mask) ------------------------------
    def compile(self) -> list[FormulaDAG]:
        """Compile to one ``FormulaDAG`` per head using each clause's hard top-k mask.

        Only valid in deploy semantics: each clause becomes a signed AND over its
        top-k selected predicates (the unselected weights are dropped). Call
        :meth:`harden` before relying on forward==denotation.
        """
        idx = self.hard_mask()  # (n_clauses, k)
        var_nodes = [Node.var(i) for i in range(self.n_features)]
        clause_nodes = []
        for c in range(self.n_clauses):
            sel_idx = [int(j) for j in idx[c]]
            sel_inputs = [var_nodes[j] for j in sel_idx]
            # build a temporary SignedRieszAnd carrying only the selected weights
            sub = SignedRieszAnd(len(sel_idx))
            with torch.no_grad():
                weights = self.effective_clause_weights(c)
                sub.w.copy_(weights[torch.tensor(sel_idx, device=weights.device)])
            clause_nodes.append(sub.build_node(inputs=sel_inputs))
        return [
            FormulaDAG(head.build_node(inputs=clause_nodes), self.n_features)
            for head in self.heads
        ]

