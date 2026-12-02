"""§3.6 Riesz-MV network container + the canonical weighted-DNF block.

The recommended canonical block (§3.7) is

    literal layer  →  Riesz-AND layer (clauses)  →  Riesz-OR layer (rule aggregation)

i.e. a weighted DNF block; stacking ``d`` of them gives a rule hierarchy where
every intermediate activation is itself a named, compilable concept.

``WeightedDNFBlock.compile()`` performs the §3.6 structural recursion: it builds
each unit's formula node over its *input subformulas* (not raw variables) and
substitutes, so the whole block compiles to one shared ``FormulaDAG`` per output
head — shared literal/clause nodes are reused (DAG, not tree). Theorem 3.7 then
says the denotation equals the block's forward pass; ``test_network.py`` checks
this end-to-end.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from . import gates
from .formula import FormulaDAG, Node
from .units import Literal, RieszAnd, RieszOr, SignedRieszAnd


class WeightedDNFBlock(nn.Module):
    """literal → AND(clauses) → OR(aggregate).

    Shapes: input ``(B, n_features)`` in [0,1]; output ``(B, n_outputs)`` in [0,1].

    Each clause is a Riesz-AND over the *literalized* inputs; each output head is a
    Riesz-OR over the clause activations. This mirrors the production wLL
    ``BanditNRNModule`` DNF path but with the RMV units, so the two can be compared
    head-to-head on the same encoded predicates.
    """

    def __init__(self, n_features: int, n_clauses: int, n_outputs: int = 1,
                 straight_through: bool = False):
        super().__init__()
        self.n_features = n_features
        self.n_clauses = n_clauses
        self.n_outputs = n_outputs

        self.literal = Literal(n_features)
        # one AND unit per clause; each sees all literalized features
        self.clauses = nn.ModuleList(
            [RieszAnd(n_features, straight_through=straight_through) for _ in range(n_clauses)]
        )
        # one OR unit per output; each sees all clause activations
        self.heads = nn.ModuleList(
            [RieszOr(n_clauses, straight_through=straight_through) for _ in range(n_outputs)]
        )

    def set_straight_through(self, flag: bool) -> None:
        """Toggle gradient-transparent clamping on all AND/OR units (§6 train leak)."""
        for c in self.clauses:
            c.straight_through = flag
        for h in self.heads:
            h.straight_through = flag

    def forward(self, x: Tensor) -> Tensor:
        lit = self.literal(x)  # (B, n_features)
        clause_acts = torch.stack(
            [clause(lit) for clause in self.clauses], dim=-1
        )  # (B, n_clauses)
        outs = torch.stack([head(clause_acts) for head in self.heads], dim=-1)
        return outs  # (B, n_outputs)

    def logits(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        """Logit view of the [0,1] head outputs, for BCE-with-logits training.

        The block output is a Łukasiewicz truth value in [0,1]; treating it as a
        probability, the logit is ``log(p/(1-p))`` with a small clamp so 0/1
        outputs stay finite. Training in logit space is more stable than raw BCE
        on the clamped probabilities.
        """
        from . import gates

        # gradient-transparent clamp so a saturated head still passes gradient to
        # the logit during straight-through training (forward value unchanged).
        p = gates.val_clamp(self.forward(x), eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)

    # -- §3.6 structural compilation ---------------------------------------
    def compile(self) -> list[FormulaDAG]:
        """Compile the block to one ``FormulaDAG`` per output head.

        Builds shared literal nodes once, shared clause AND-nodes once, then each
        head's OR-node over the clause nodes — so the returned DAGs share their
        common subgraphs (the literal and clause layers).
        """
        # literal layer: one node per input feature, over raw input variables
        lit_nodes = self.literal.build_nodes(
            inputs=[Node.var(i) for i in range(self.n_features)]
        )
        # clause layer: each AND-node over the literal nodes (shared)
        clause_nodes = [clause.build_node(inputs=lit_nodes) for clause in self.clauses]
        # head layer: each OR-node over the clause nodes (shared)
        return [
            FormulaDAG(head.build_node(inputs=clause_nodes), self.n_features)
            for head in self.heads
        ]


class SparseWeightedDNFBlock(nn.Module):
    """Sparse-clause weighted DNF: each clause AND-s over a fixed ``k``-predicate mask.

    This is the structural fix for the dense-AND saturation wall (NOTES Q5): a
    clause over ``k`` predicates has ``Σ wᵢ(1-xᵢ)`` over ``k`` terms, not ``d``, so
    it sits in the active band and discriminates. The mask is fixed per clause at
    construction — matching the wLL ``LukasiewiczChannelBlock.mask`` and its
    ``n_selected_features_input``.

    Mask sampling:
    - ``select_probs=None`` (default): each clause gets ``k`` *uniform-random*
      distinct predicates — no selection intelligence, so a head-to-head isolates
      the RMV unit vs the wLL unit, not the feature-selection strategy.
    - ``select_probs`` given (length ``n_features``, ≥0): each clause samples ``k``
      distinct predicates ∝ ``select_probs`` (e.g. MIC(predicate, target)). This is
      a **performance-matching measure** — it borrows a selection signal and is
      quarantined as such (`experiments/QUARANTINE.md`). Report only beside the
      uniform-random arm, never as the headline RMV config.

    Shapes: input ``(B, n_features)`` in [0,1]; output ``(B, n_outputs)`` in [0,1].
    A single shared ``Literal`` carries one λ per predicate (tied to predicate
    identity); each clause gathers the ``k`` literal values it owns.
    """

    def __init__(self, n_features: int, n_clauses: int, k: int, n_outputs: int = 1,
                 straight_through: bool = False, seed: int | None = None,
                 select_probs: Tensor | None = None):
        super().__init__()
        assert 1 <= k <= n_features, "k must be in [1, n_features]"
        self.n_features = n_features
        self.n_clauses = n_clauses
        self.k = k
        self.n_outputs = n_outputs

        self.literal = Literal(n_features)
        self.clauses = nn.ModuleList(
            [RieszAnd(k, straight_through=straight_through) for _ in range(n_clauses)]
        )
        self.heads = nn.ModuleList(
            [RieszOr(n_clauses, straight_through=straight_through) for _ in range(n_outputs)]
        )

        # fixed predicate mask per clause: (n_clauses, k) of feature indices
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(seed)
        if select_probs is None:
            # uniform random: argtop-k of uniform noise gives distinct indices
            mask = torch.empty(n_clauses, n_features).uniform_(0, 1, generator=g).topk(
                k, dim=-1
            ).indices
        else:
            probs = torch.as_tensor(select_probs, dtype=torch.float32).clamp(min=0.0)
            assert probs.numel() == n_features, "select_probs must have length n_features"
            if probs.sum() <= 0:  # degenerate signal → fall back to uniform
                probs = torch.ones(n_features)
            # sample k distinct predicates per clause ∝ probs (without replacement)
            rows = [
                torch.multinomial(probs, k, replacement=False, generator=g)
                for _ in range(n_clauses)
            ]
            mask = torch.stack(rows, dim=0)
        self.register_buffer("mask", mask)

    def set_straight_through(self, flag: bool) -> None:
        for c in self.clauses:
            c.straight_through = flag
        for h in self.heads:
            h.straight_through = flag

    def forward(self, x: Tensor) -> Tensor:
        lit = self.literal(x)  # (B, n_features)
        # gather each clause's k literals: (B, n_clauses, k)
        gathered = lit[:, self.mask]  # advanced indexing: (B, n_clauses, k)
        clause_acts = torch.stack(
            [self.clauses[c](gathered[:, c, :]) for c in range(self.n_clauses)], dim=-1
        )  # (B, n_clauses)
        outs = torch.stack([head(clause_acts) for head in self.heads], dim=-1)
        return outs

    def logits(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        from . import gates

        p = gates.val_clamp(self.forward(x), eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)

    def compile(self) -> list[FormulaDAG]:
        """Compile to one ``FormulaDAG`` per head; clauses reference only their k vars."""
        lit_nodes = self.literal.build_nodes(
            inputs=[Node.var(i) for i in range(self.n_features)]
        )
        clause_nodes = []
        for c in range(self.n_clauses):
            sel = [lit_nodes[int(j)] for j in self.mask[c]]
            clause_nodes.append(self.clauses[c].build_node(inputs=sel))
        return [
            FormulaDAG(head.build_node(inputs=clause_nodes), self.n_features)
            for head in self.heads
        ]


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


class ContribMaskDNFBlock(nn.Module):
    """DNF block whose clause selection is a *readout of contribution*, not a
    separate learned logit.

    Motivation (basin diagnosis, NOTES Q6): the logit-based
    :class:`LearnableMaskDNFBlock` thrashes — as ``τ_sel→0`` the top-k flips on
    near-tied *logits*, which are decoupled from what actually matters (a
    predicate's contribution to the clause). Here there is **no selection logit**:
    each clause has only signed weights ``w`` (a :class:`SignedRieszAnd` over all
    d), and predicate i's *contribution* is

        cᵢ = |wᵢ| · v̄ᵢ ,   v̄ᵢ = E_x[1 − sense_i]   (mean penalty it applies)

    The active set is the predicates with the largest ``cᵢ``, **thresholded** (keep
    ``cᵢ ≥ rel_thresh · max_c cᵢ``) and **capped at ``k_max``**. So clauses are
    variable-size (2..k_max) — a predicate the weights drive toward 0 drops out by
    itself (``~0 = pruned``, honoured structurally). Because selection tracks the
    weights, it settles when the weights settle — no free parameter to thrash.

    Straight-through: forward uses the hard contribution mask; gradient flows via a
    soft contribution proxy. At deploy, :meth:`harden` snapshots ``v̄`` on the
    calibration batch so the mask is a *fixed* function of (frozen weights, frozen
    v̄), and the block compiles exactly (I1).
    """

    def __init__(self, n_features: int, n_clauses: int, k_max: int, n_outputs: int = 1,
                 rel_thresh: float = 0.1, straight_through: bool = True,
                 tau_sel: float = 0.05):
        super().__init__()
        assert 1 <= k_max <= n_features
        self.n_features = n_features
        self.n_clauses = n_clauses
        self.k_max = k_max
        self.rel_thresh = rel_thresh
        self.tau_sel = tau_sel
        self._hard = False
        self.clauses = nn.ModuleList(
            [SignedRieszAnd(n_features, straight_through=straight_through)
             for _ in range(n_clauses)]
        )
        self.heads = nn.ModuleList(
            [RieszOr(n_clauses, straight_through=straight_through)
             for _ in range(n_outputs)]
        )
        # frozen mean-violation snapshot, set at harden(); shape (n_clauses, d)
        self.register_buffer("vbar_frozen", torch.zeros(n_clauses, n_features))
        self._calibrated = False

    def _stack_w(self) -> Tensor:
        return torch.stack([c.w for c in self.clauses], dim=0)  # (n_clauses, d)

    def _vbar(self, x: Tensor) -> Tensor:
        """Mean violation per (clause, predicate): E[1 − sense_i]."""
        w = self._stack_w()
        sp = (w >= 0).float()
        xbar = x.mean(0)  # (d,)
        return sp * (1.0 - xbar) + (1.0 - sp) * xbar  # (n_clauses, d)

    def contribution(self, x: Tensor) -> Tensor:
        vbar = self.vbar_frozen if (self._hard and self._calibrated) else self._vbar(x)
        return self._stack_w().abs() * vbar  # (n_clauses, d)

    def mask_from_contrib(self, c: Tensor) -> Tensor:
        """Hard 0/1 active mask: top-k_max by contribution AND ≥ rel_thresh·max."""
        # scatter on topk indices, not (c >= kth): a >=-kth test balloons past
        # k_max on ties — e.g. all-zero contributions would select everything
        keep = torch.zeros_like(c)
        keep.scatter_(1, c.topk(self.k_max, dim=-1).indices, 1.0)
        mx = c.max(dim=-1, keepdim=True).values + 1e-12
        return keep * (c >= self.rel_thresh * mx).float()

    # -- mode ---------------------------------------------------------------
    def harden(self, calib_x: Tensor | None = None) -> None:
        """Deploy mode. If ``calib_x`` given, freeze v̄ on it so the mask is fixed."""
        if calib_x is not None:
            with torch.no_grad():
                self.vbar_frozen.copy_(self._vbar(calib_x))
            self._calibrated = True
        self._hard = True

    def soften(self) -> None:
        self._hard = False

    def gate_matrix(self, x: Tensor) -> Tensor:
        c = self.contribution(x)
        hard = self.mask_from_contrib(c)
        if self._hard:
            return hard
        # straight-through: value = hard, gradient via soft contribution ranking
        kth = c.topk(self.k_max, dim=-1).values[:, -1:].detach()
        soft = torch.sigmoid((c - kth) / self.tau_sel)
        return hard + (soft - soft.detach())

    def set_straight_through(self, flag: bool) -> None:
        for c in self.clauses:
            c.straight_through = flag
        for h in self.heads:
            h.straight_through = flag

    # -- forward ------------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        from . import gates as _g

        gate = self.gate_matrix(x)  # (n_clauses, d)
        clause_acts = []
        for ci, clause in enumerate(self.clauses):
            sp = (clause.w >= 0).float()
            a = clause.w.abs() * gate[ci]  # |w|·gate, not |w·gate| — see _signed_and
            pos = (a * sp * (1.0 - x)).sum(-1)
            neg = (a * (1.0 - sp) * x).sum(-1)
            t = 1.0 - (pos + neg)
            act = _g.val_clamp(t, 0.0, 1.0) if clause.straight_through else t.clamp(0.0, 1.0)
            clause_acts.append(act)
        clause_acts = torch.stack(clause_acts, dim=-1)
        return torch.stack([h(clause_acts) for h in self.heads], dim=-1)

    def logits(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        from . import gates

        p = gates.val_clamp(self.forward(x), eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)

    def active_mask(self) -> Tensor:
        """Deploy active mask from the frozen calibration (requires harden(calib))."""
        assert self._calibrated, "call harden(calib_x) before reading the deploy mask"
        return self.mask_from_contrib(self._stack_w().abs() * self.vbar_frozen)

    # -- §3.6 compilation (deploy, fixed mask) ------------------------------
    def compile(self) -> list[FormulaDAG]:
        """Compile to one ``FormulaDAG`` per head over each clause's frozen active set."""
        mask = self.active_mask()  # (n_clauses, d)
        var_nodes = [Node.var(i) for i in range(self.n_features)]
        clause_nodes = []
        for c in range(self.n_clauses):
            sel_idx = torch.where(mask[c] > 0)[0].tolist()
            if not sel_idx:  # degenerate empty clause → constant-1 (AND of nothing)
                sel_idx = [int(self._stack_w()[c].abs().argmax())]
            sel_inputs = [var_nodes[j] for j in sel_idx]
            sub = SignedRieszAnd(len(sel_idx))
            with torch.no_grad():
                sub.w.copy_(self.clauses[c].w[torch.tensor(sel_idx)])
            clause_nodes.append(sub.build_node(inputs=sel_inputs))
        return [
            FormulaDAG(head.build_node(inputs=clause_nodes), self.n_features)
            for head in self.heads
        ]


__all__ = [
    "WeightedDNFBlock",
    "SparseWeightedDNFBlock",
    "LearnableMaskDNFBlock",
    "ContribMaskDNFBlock",
]
