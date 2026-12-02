"""FormulaDAG — the symbolic R\\L circuit that realizes invariant I1.

A unit's ``compile()`` returns a ``FormulaDAG``: an explicit term in
Riesz–Łukasiewicz logic whose denotation (``.denote(x)``) equals the unit's
forward semantics *exactly* on [0,1]ⁿ (Theorem 3.7). Shared subgraphs compile to
shared nodes, so the whole network compiles to a circuit (DAG), not a tree.

Node kinds mirror the connectives:

    VAR     leaf, an input coordinate x_i
    CONST   ∇_b 1  (constant b ∈ [0,1])
    NEG     ¬ φ
    DIL     ∇_r φ          (r the scalar; r ∈ [0,1] in the real model)
    OSUM    φ_1 ⊕ … ⊕ φ_k  = min(1, Σ)
    OPROD   φ_1 ⊙ … ⊙ φ_k  = max(0, Σ - (k-1))
    MIN     φ_1 ∧ … ∧ φ_k  (lattice meet)
    MAX     φ_1 ∨ … ∨ φ_k  (lattice join)

The two facilities that make this more than a pretty-printer:

* ``quantize(q)`` rounds every DIL/CONST scalar to the nearest element of
  (1/q)ℤ ∩ [0,1], producing a *DMV / rational Łukasiewicz* formula, and returns
  the §5.3 additive error bound ``ε · (#δ-paths to output)``. Because every gate
  is 1-Lipschitz, the per-node error accumulates additively along paths.

* ``to_milp()`` emits the mixed-integer linear encoding: each ⊕/⊙ clamp becomes
  linear inequalities plus one saturation-indicator binary (exact even when the
  clamp is active); lattice min/max gets one selector binary per argument. The
  constraint set is MILP/SMT-checkable.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Node algebra
# ---------------------------------------------------------------------------

_VAR = "VAR"
_CONST = "CONST"
_NEG = "NEG"
_DIL = "DIL"
_OSUM = "OSUM"
_OPROD = "OPROD"
_MIN = "MIN"
_MAX = "MAX"

@dataclass(eq=False)
class Node:
    """One node of an R\\L formula DAG."""

    kind: str
    children: tuple["Node", ...] = ()
    # scalar payload: var index for VAR, constant for CONST, dilation r for DIL
    var_index: int | None = None
    const: float | None = None
    scalar: float | None = None

    # ---- constructors -----------------------------------------------------
    # NB: builders are named so they never collide with a field name (a method
    # named ``const`` would shadow the ``const`` field as a class attribute and
    # make ``node.const`` return the function on instances that don't set it).
    @staticmethod
    def var(i: int) -> "Node":
        return Node(_VAR, var_index=i)

    @staticmethod
    def constant(b: float) -> "Node":
        return Node(_CONST, const=float(b))

    @staticmethod
    def neg(phi: "Node") -> "Node":
        return Node(_NEG, (phi,))

    @staticmethod
    def dil(r: float, phi: "Node") -> "Node":
        return Node(_DIL, (phi,), scalar=float(r))

    @staticmethod
    def osum(args: Iterable["Node"]) -> "Node":
        return Node(_OSUM, tuple(args))

    @staticmethod
    def oprod(args: Iterable["Node"]) -> "Node":
        return Node(_OPROD, tuple(args))

    @staticmethod
    def lat_min(args: Iterable["Node"]) -> "Node":
        return Node(_MIN, tuple(args))

    @staticmethod
    def lat_max(args: Iterable["Node"]) -> "Node":
        return Node(_MAX, tuple(args))


@dataclass(frozen=True)
class FormulaCompression:
    """A compressed formula together with a uniform [0, 1]^n error bound."""

    formula: "FormulaDAG"
    original_nodes: int
    exact_nodes: int
    compressed_nodes: int
    uniform_error_bound: float
    pruning_error_bound: float
    quantization_error_bound: float
    quantization_grid: int | None
    pruned_scalars: tuple[dict, ...]

    def to_dict(self, feature_names: Sequence[str] | None = None) -> dict:
        return {
            "schema": "cpi-formula-compression-v1",
            "original_nodes": self.original_nodes,
            "exact_nodes": self.exact_nodes,
            "compressed_nodes": self.compressed_nodes,
            "nodes_removed_exact": self.original_nodes - self.exact_nodes,
            "nodes_removed_total": self.original_nodes - self.compressed_nodes,
            "compression_ratio": self.compressed_nodes / max(self.original_nodes, 1),
            "uniform_error_bound": self.uniform_error_bound,
            "pruning_error_bound": self.pruning_error_bound,
            "quantization_error_bound": self.quantization_error_bound,
            "quantization_grid": self.quantization_grid,
            "pruned_scalars": list(self.pruned_scalars),
            "formula": self.formula.to_dict(feature_names),
        }


@dataclass(frozen=True)
class FormulaDomainSimplification:
    """An exact simplification certificate over a declared input box."""

    formula: "FormulaDAG"
    input_bounds: tuple[tuple[float, float], ...]
    original_nodes: int
    globally_simplified_nodes: int
    domain_simplified_nodes: int

    def to_dict(self, feature_names: Sequence[str] | None = None) -> dict:
        return {
            "schema": "cpi-formula-domain-simplification-v1",
            "certificate_kind": "exact_on_declared_input_box",
            "input_bounds": [list(pair) for pair in self.input_bounds],
            "original_nodes": self.original_nodes,
            "globally_simplified_nodes": self.globally_simplified_nodes,
            "domain_simplified_nodes": self.domain_simplified_nodes,
            "nodes_removed_global": self.original_nodes - self.globally_simplified_nodes,
            "nodes_removed_domain": (
                self.globally_simplified_nodes - self.domain_simplified_nodes
            ),
            "formula": self.formula.to_dict(feature_names),
        }


class FormulaDAG:
    """A rooted R\\L circuit over ``n_inputs`` variables.

    ``root`` is the output node. Internal nodes may be shared (DAG), so traversal
    memoizes by python object identity.
    """

    def __init__(self, root: Node, n_inputs: int):
        self.root = root
        self.n_inputs = n_inputs

    # -- evaluation (denotation) -------------------------------------------
    def denote(self, x: Tensor) -> Tensor:
        """Evaluate ⟦formula⟧ at ``x`` of shape ``(..., n_inputs)``.

        Must equal the source unit's forward semantics on [0,1]ⁿ (I1 / Thm 3.7).
        """
        memo: dict[int, Tensor] = {}

        def ev(node: Node) -> Tensor:
            key = id(node)
            cached = memo.get(key)
            if cached is not None:
                return cached
            k = node.kind
            if k == _VAR:
                out = x[..., node.var_index]
            elif k == _CONST:
                out = torch.full_like(x[..., 0], node.const)
            elif k == _NEG:
                out = 1.0 - ev(node.children[0])
            elif k == _DIL:
                out = node.scalar * ev(node.children[0])
            elif k == _OSUM:
                acc = ev(node.children[0])
                for c in node.children[1:]:
                    acc = acc + ev(c)
                out = acc.clamp(max=1.0)
            elif k == _OPROD:
                acc = ev(node.children[0])
                for c in node.children[1:]:
                    acc = acc + ev(c)
                out = (acc - (len(node.children) - 1)).clamp(min=0.0)
            elif k == _MIN:
                out = ev(node.children[0])
                for c in node.children[1:]:
                    out = torch.minimum(out, ev(c))
            elif k == _MAX:
                out = ev(node.children[0])
                for c in node.children[1:]:
                    out = torch.maximum(out, ev(c))
            else:  # pragma: no cover - guarded by constructors
                raise ValueError(f"unknown node kind {k!r}")
            memo[key] = out
            return out

        return ev(self.root)

    # -- structural stats ---------------------------------------------------
    def nodes(self) -> list[Node]:
        seen: dict[int, Node] = {}
        order: list[Node] = []

        def walk(node: Node) -> None:
            if id(node) in seen:
                return
            seen[id(node)] = node
            for c in node.children:
                walk(c)
            order.append(node)

        walk(self.root)
        return order

    def size(self) -> int:
        """Number of distinct nodes (DAG size)."""
        return len(self.nodes())

    def specialize(self, assignments: dict[int, float]) -> "FormulaDAG":
        """Substitute declared input coordinates by constants and simplify."""
        normalized = {int(index): float(value) for index, value in assignments.items()}
        if any(index < 0 or index >= self.n_inputs for index in normalized):
            raise ValueError("specialized variable index is out of bounds")
        if any(value < 0.0 or value > 1.0 for value in normalized.values()):
            raise ValueError("specialized values must lie in [0, 1]")
        rebuilt: dict[int, Node] = {}

        def rebuild(node: Node) -> Node:
            identity = id(node)
            cached = rebuilt.get(identity)
            if cached is not None:
                return cached
            if node.kind == _VAR and int(node.var_index) in normalized:
                out = Node.constant(normalized[int(node.var_index)])
            else:
                out = Node(
                    node.kind,
                    tuple(rebuild(child) for child in node.children),
                    var_index=node.var_index,
                    const=node.const,
                    scalar=node.scalar,
                )
            rebuilt[identity] = out
            return out

        return FormulaDAG(rebuild(self.root), self.n_inputs).simplify()

    @staticmethod
    def joint_size(*formulas: "FormulaDAG") -> int:
        """Count structural nodes once across several executable formulas."""
        fingerprints: set[tuple] = set()
        memo: dict[int, tuple] = {}

        def fingerprint(node: Node) -> tuple:
            cached = memo.get(id(node))
            if cached is not None:
                return cached
            value = (
                node.kind,
                node.var_index,
                node.const,
                node.scalar,
                tuple(fingerprint(child) for child in node.children),
            )
            memo[id(node)] = value
            fingerprints.add(value)
            return value

        for formula in formulas:
            fingerprint(formula.root)
        return len(fingerprints)

    def interval_bounds(
        self,
        input_bounds: Sequence[tuple[float, float]] | None = None,
    ) -> dict[int, tuple[float, float]]:
        """Propagate a sound interval through every node of the circuit."""
        bounds = self._validated_input_bounds(input_bounds)
        intervals: dict[int, tuple[float, float]] = {}
        for node in self.nodes():
            if node.kind == _VAR:
                interval = bounds[int(node.var_index)]
            elif node.kind == _CONST:
                interval = (float(node.const), float(node.const))
            elif node.kind == _NEG:
                low, high = intervals[id(node.children[0])]
                interval = (1.0 - high, 1.0 - low)
            elif node.kind == _DIL:
                low, high = intervals[id(node.children[0])]
                scalar = float(node.scalar)
                products = (scalar * low, scalar * high)
                interval = (min(products), max(products))
            elif node.kind == _OSUM:
                child_bounds = [intervals[id(child)] for child in node.children]
                interval = (
                    min(1.0, sum(low for low, _ in child_bounds)),
                    min(1.0, sum(high for _, high in child_bounds)),
                )
            elif node.kind == _OPROD:
                child_bounds = [intervals[id(child)] for child in node.children]
                offset = len(node.children) - 1
                interval = (
                    max(0.0, sum(low for low, _ in child_bounds) - offset),
                    max(0.0, sum(high for _, high in child_bounds) - offset),
                )
            elif node.kind == _MIN:
                child_bounds = [intervals[id(child)] for child in node.children]
                interval = (
                    min(low for low, _ in child_bounds),
                    min(high for _, high in child_bounds),
                )
            elif node.kind == _MAX:
                child_bounds = [intervals[id(child)] for child in node.children]
                interval = (
                    max(low for low, _ in child_bounds),
                    max(high for _, high in child_bounds),
                )
            else:  # pragma: no cover
                raise ValueError(f"unknown node kind {node.kind!r}")
            intervals[id(node)] = (
                max(0.0, min(1.0, interval[0])),
                max(0.0, min(1.0, interval[1])),
            )
        return intervals

    def _validated_input_bounds(
        self,
        input_bounds: Sequence[tuple[float, float]] | None,
    ) -> tuple[tuple[float, float], ...]:
        raw = (
            tuple((0.0, 1.0) for _ in range(self.n_inputs))
            if input_bounds is None
            else tuple((float(low), float(high)) for low, high in input_bounds)
        )
        if len(raw) != self.n_inputs:
            raise ValueError("input_bounds must match n_inputs")
        if any(low < 0.0 or high > 1.0 or low > high for low, high in raw):
            raise ValueError("every input bound must satisfy 0 <= low <= high <= 1")
        return raw

    # -- exact simplification and explanation export ----------------------
    def simplify(self) -> "FormulaDAG":
        """Return a semantics-preserving, hash-consed normal form.

        The rewrite set is deliberately conservative.  It performs constant
        folding, removes neutral/absorbing elements, flattens associative
        connectives, applies double-negation and lattice absorption, and shares
        structurally identical subgraphs.  Every rewrite is an identity of the
        [0, 1] Riesz--Lukasiewicz semantics; approximation/quantization belongs
        in :meth:`quantize`, not here.
        """
        memo: dict[int, Node] = {}
        interned: dict[tuple, Node] = {}

        def scalar_key(value: float | None) -> float | None:
            if value is None:
                return None
            value = float(value)
            return 0.0 if value == 0.0 else value

        def key(node: Node) -> tuple:
            return (
                node.kind,
                node.var_index,
                scalar_key(node.const),
                scalar_key(node.scalar),
                tuple(key(child) for child in node.children),
            )

        def make(
            kind: str,
            children: tuple[Node, ...] = (),
            *,
            var_index: int | None = None,
            const: float | None = None,
            scalar: float | None = None,
        ) -> Node:
            candidate = Node(
                kind,
                children,
                var_index=var_index,
                const=const,
                scalar=scalar,
            )
            structural_key = key(candidate)
            return interned.setdefault(structural_key, candidate)

        def constant(value: float) -> Node:
            return make(_CONST, const=min(1.0, max(0.0, float(value))))

        def is_const(node: Node, value: float | None = None) -> bool:
            return node.kind == _CONST and (
                value is None or float(node.const) == float(value)
            )

        def complement_pair(children: Sequence[Node]) -> bool:
            child_keys = {key(child) for child in children}
            for child in children:
                if child.kind == _NEG and key(child.children[0]) in child_keys:
                    return True
                if key(make(_NEG, (child,))) in child_keys:
                    return True
            return False

        def canonical_children(children: Iterable[Node]) -> tuple[Node, ...]:
            return tuple(sorted(children, key=lambda child: repr(key(child))))

        def rebuild(node: Node) -> Node:
            cached = memo.get(id(node))
            if cached is not None:
                return cached
            children = tuple(rebuild(child) for child in node.children)
            kind = node.kind

            if kind == _VAR:
                out = make(_VAR, var_index=node.var_index)
            elif kind == _CONST:
                out = constant(float(node.const))
            elif kind == _NEG:
                child = children[0]
                if is_const(child):
                    out = constant(1.0 - float(child.const))
                elif child.kind == _NEG:
                    out = child.children[0]
                else:
                    out = make(_NEG, (child,))
            elif kind == _DIL:
                child = children[0]
                scalar = float(node.scalar)
                if scalar == 0.0 or is_const(child, 0.0):
                    out = constant(0.0)
                elif scalar == 1.0:
                    out = child
                elif is_const(child):
                    out = constant(scalar * float(child.const))
                elif child.kind == _DIL:
                    out = make(
                        _DIL,
                        child.children,
                        scalar=scalar * float(child.scalar),
                    )
                else:
                    out = make(_DIL, (child,), scalar=scalar)
            elif kind in (_OSUM, _OPROD):
                flat: list[Node] = []
                for child in children:
                    flat.extend(child.children if child.kind == kind else (child,))
                if kind == _OSUM:
                    if any(is_const(child, 1.0) for child in flat) or complement_pair(flat):
                        out = constant(1.0)
                    else:
                        const_sum = sum(
                            float(child.const) for child in flat if is_const(child)
                        )
                        kept = [child for child in flat if not is_const(child)]
                        if const_sum >= 1.0:
                            out = constant(1.0)
                        else:
                            if const_sum > 0.0:
                                kept.append(constant(const_sum))
                            # r*x ⊕ s*x = (r+s)*x whenever r+s <= 1.
                            dilation_groups: dict[tuple, list[Node]] = {}
                            ordinary: list[Node] = []
                            for child in kept:
                                if child.kind == _DIL:
                                    dilation_groups.setdefault(
                                        key(child.children[0]), []
                                    ).append(child)
                                else:
                                    ordinary.append(child)
                            kept = ordinary
                            for group in dilation_groups.values():
                                scalar_sum = sum(float(item.scalar) for item in group)
                                if len(group) > 1 and scalar_sum <= 1.0:
                                    kept.append(
                                        make(
                                            _DIL,
                                            (group[0].children[0],),
                                            scalar=scalar_sum,
                                        )
                                    )
                                else:
                                    kept.extend(group)
                            kept = list(canonical_children(kept))
                            if len(kept) > 1 and all(
                                child.kind == _NEG for child in kept
                            ):
                                # ¬x1 ⊕ ... ⊕ ¬xk = ¬(x1 ⊙ ... ⊙ xk).
                                inner = make(
                                    _OPROD,
                                    canonical_children(
                                        child.children[0] for child in kept
                                    ),
                                )
                                out = make(_NEG, (inner,))
                            else:
                                out = (
                                    constant(0.0) if not kept
                                    else kept[0] if len(kept) == 1
                                    else make(_OSUM, tuple(kept))
                                )
                else:
                    if any(is_const(child, 0.0) for child in flat) or complement_pair(flat):
                        out = constant(0.0)
                    else:
                        constants = [float(child.const) for child in flat if is_const(child)]
                        kept = [child for child in flat if not is_const(child)]
                        if constants:
                            combined = max(0.0, sum(constants) - (len(constants) - 1))
                            if combined == 0.0:
                                out = constant(0.0)
                                memo[id(node)] = out
                                return out
                            if combined < 1.0:
                                kept.append(constant(combined))
                        kept = list(canonical_children(kept))
                        if len(kept) > 1 and all(
                            child.kind == _NEG for child in kept
                        ):
                            # ¬x1 ⊙ ... ⊙ ¬xk = ¬(x1 ⊕ ... ⊕ xk).
                            inner = make(
                                _OSUM,
                                canonical_children(
                                    child.children[0] for child in kept
                                ),
                            )
                            out = make(_NEG, (inner,))
                        else:
                            out = (
                                constant(1.0) if not kept
                                else kept[0] if len(kept) == 1
                                else make(_OPROD, tuple(kept))
                            )
            elif kind in (_MIN, _MAX):
                flat = []
                for child in children:
                    flat.extend(child.children if child.kind == kind else (child,))
                unique = {key(child): child for child in flat}
                flat = list(unique.values())
                absorbing = 0.0 if kind == _MIN else 1.0
                neutral = 1.0 if kind == _MIN else 0.0
                if any(is_const(child, absorbing) for child in flat):
                    out = constant(absorbing)
                else:
                    flat = [child for child in flat if not is_const(child, neutral)]
                    opposite = _MAX if kind == _MIN else _MIN
                    direct_keys = {key(child) for child in flat}
                    absorbed: list[Node] = []
                    for child in flat:
                        if child.kind == opposite and any(
                            key(grandchild) in direct_keys for grandchild in child.children
                        ):
                            continue
                        absorbed.append(child)
                    flat = list(canonical_children(absorbed))
                    out = (
                        constant(neutral) if not flat
                        else flat[0] if len(flat) == 1
                        else make(kind, tuple(flat))
                    )
            else:  # pragma: no cover - guarded by the node constructors
                raise ValueError(f"unknown node kind {kind!r}")
            memo[id(node)] = out
            return out

        return FormulaDAG(rebuild(self.root), self.n_inputs)

    def simplify_on_domain(
        self,
        input_bounds: Sequence[tuple[float, float]],
    ) -> FormulaDomainSimplification:
        """Simplify exactly for every input inside a declared axis-aligned box.

        Interval proofs can eliminate a gate whose value is fixed throughout
        the box and can resolve lattice min/max when one child dominates all
        others.  The result need not be equivalent outside the declared box,
        so the bounds travel with the returned certificate.
        """
        validated = self._validated_input_bounds(input_bounds)
        global_formula = self.simplify()
        intervals = global_formula.interval_bounds(validated)
        rebuilt: dict[int, Node] = {}

        def rebuild(node: Node) -> Node:
            identity = id(node)
            cached = rebuilt.get(identity)
            if cached is not None:
                return cached
            low, high = intervals[identity]
            children = tuple(rebuild(child) for child in node.children)
            if low == high:
                out = Node.constant(low)
            elif node.kind == _MIN:
                child_intervals = [intervals[id(child)] for child in node.children]
                winner = next(
                    (
                        index
                        for index, (_, upper) in enumerate(child_intervals)
                        if all(
                            upper <= other_low
                            for other_index, (other_low, _) in enumerate(child_intervals)
                            if other_index != index
                        )
                    ),
                    None,
                )
                out = children[winner] if winner is not None else Node.lat_min(children)
            elif node.kind == _MAX:
                child_intervals = [intervals[id(child)] for child in node.children]
                winner = next(
                    (
                        index
                        for index, (lower, _) in enumerate(child_intervals)
                        if all(
                            lower >= other_high
                            for other_index, (_, other_high) in enumerate(child_intervals)
                            if other_index != index
                        )
                    ),
                    None,
                )
                out = children[winner] if winner is not None else Node.lat_max(children)
            else:
                out = Node(
                    node.kind,
                    children,
                    var_index=node.var_index,
                    const=node.const,
                    scalar=node.scalar,
                )
            rebuilt[identity] = out
            return out

        domain_formula = FormulaDAG(
            rebuild(global_formula.root), global_formula.n_inputs
        ).simplify()
        return FormulaDomainSimplification(
            formula=domain_formula,
            input_bounds=validated,
            original_nodes=self.size(),
            globally_simplified_nodes=global_formula.size(),
            domain_simplified_nodes=domain_formula.size(),
        )

    def to_dict(self, feature_names: Sequence[str] | None = None) -> dict:
        """Export a deterministic, JSON-serializable global computation graph."""
        if feature_names is None:
            names = [f"x{i}" for i in range(self.n_inputs)]
        else:
            names = list(feature_names)
            if len(names) != self.n_inputs:
                raise ValueError("feature_names must match n_inputs")
        nodes = self.nodes()
        identifiers = {id(node): f"n{index}" for index, node in enumerate(nodes)}
        records = []
        for node in nodes:
            record = {
                "id": identifiers[id(node)],
                "kind": node.kind,
                "children": [identifiers[id(child)] for child in node.children],
            }
            if node.kind == _VAR:
                record.update(index=int(node.var_index), name=names[int(node.var_index)])
            elif node.kind == _CONST:
                record["value"] = float(node.const)
            elif node.kind == _DIL:
                record["scalar"] = float(node.scalar)
            records.append(record)
        return {
            "schema": "cpi-formula-dag-v1",
            "n_inputs": self.n_inputs,
            "feature_names": names,
            "root": identifiers[id(self.root)],
            "node_count": len(nodes),
            "nodes": records,
        }

    def to_text(
        self,
        feature_names: Sequence[str] | None = None,
        *,
        precision: int = 6,
    ) -> str:
        """Render the global DAG as stable, shared-node assignments."""
        exported = self.to_dict(feature_names)
        symbols = {
            _NEG: "not",
            _DIL: "scale",
            _OSUM: "luk_or",
            _OPROD: "luk_and",
            _MIN: "min",
            _MAX: "max",
        }
        lines: list[str] = []
        for node in exported["nodes"]:
            kind = node["kind"]
            if kind == _VAR:
                expression = node["name"]
            elif kind == _CONST:
                expression = f"{node['value']:.{precision}g}"
            elif kind == _DIL:
                expression = (
                    f"{symbols[kind]}({node['scalar']:.{precision}g}, "
                    f"{node['children'][0]})"
                )
            elif kind == _NEG:
                expression = f"{symbols[kind]}({node['children'][0]})"
            else:
                expression = f"{symbols[kind]}({', '.join(node['children'])})"
            lines.append(f"{node['id']} := {expression}")
        lines.append(f"output := {exported['root']}")
        return "\n".join(lines)

    def to_plf_expression(
        self,
        feature_names: Sequence[str] | None = None,
        *,
        precision: int = 6,
    ) -> str:
        """Render the exact circuit as a continuous piecewise-linear expression.

        Input variables are treated as named atoms.  Consequently a nonlinear
        invented predicate may remain an atom while every downstream operation
        is displayed explicitly as ``min``/``max`` of affine expressions.
        """
        exported = self.to_dict(feature_names)
        node_objects = self.nodes()
        interval_map = self.interval_bounds()
        exported_intervals = {
            record["id"]: interval_map[id(node)]
            for record, node in zip(exported["nodes"], node_objects)
        }
        expressions: dict[str, str] = {}
        for node in exported["nodes"]:
            kind = node["kind"]
            children = [expressions[child] for child in node["children"]]
            if kind == _VAR:
                value = node["name"]
            elif kind == _CONST:
                value = f"{node['value']:.{precision}g}"
            elif kind == _DIL:
                value = f"{node['scalar']:.{precision}g}*({children[0]})"
            elif kind == _NEG:
                child_record = next(
                    item for item in exported["nodes"] if item["id"] == node["children"][0]
                )
                if child_record["kind"] == _OSUM:
                    terms = [expressions[item] for item in child_record["children"]]
                    value = f"max(0, 1-({' + '.join(terms)}))"
                else:
                    value = f"(1-({children[0]}))"
            elif kind == _OSUM:
                upper_sum = sum(
                    exported_intervals[child][1] for child in node["children"]
                )
                joined = " + ".join(children)
                value = joined if upper_sum <= 1.0 else f"min(1, {joined})"
            elif kind == _OPROD:
                value = f"max(0, {' + '.join(children)}-{len(children) - 1})"
            elif kind == _MIN:
                value = f"min({', '.join(children)})"
            elif kind == _MAX:
                value = f"max({', '.join(children)})"
            else:  # pragma: no cover
                raise ValueError(f"unknown node kind {kind!r}")
            expressions[node["id"]] = value
        return expressions[exported["root"]]

    def trace(
        self,
        x: Sequence[float] | Tensor,
        feature_names: Sequence[str] | None = None,
    ) -> dict:
        """Return an exact node-by-node trace for one input row."""
        tensor = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
        if tensor.numel() != self.n_inputs:
            raise ValueError("trace input must contain exactly n_inputs values")
        exported = self.to_dict(feature_names)
        values: dict[str, float] = {}
        traced = []
        for node in exported["nodes"]:
            kind = node["kind"]
            children = node["children"]
            inputs = [values[child] for child in children]
            decision: dict[str, object] = {}
            if kind == _VAR:
                value = float(tensor[node["index"]])
            elif kind == _CONST:
                value = float(node["value"])
            elif kind == _NEG:
                value = 1.0 - inputs[0]
            elif kind == _DIL:
                value = float(node["scalar"]) * inputs[0]
            elif kind == _OSUM:
                raw = sum(inputs)
                value = min(1.0, raw)
                decision = {"raw_sum": raw, "saturated": raw >= 1.0}
            elif kind == _OPROD:
                raw = sum(inputs) - (len(inputs) - 1)
                value = max(0.0, raw)
                decision = {"raw_sum_minus_offset": raw, "active": raw > 0.0}
            elif kind in (_MIN, _MAX):
                value = min(inputs) if kind == _MIN else max(inputs)
                decision = {
                    "selected_children": [
                        child for child, child_value in zip(children, inputs)
                        if child_value == value
                    ]
                }
            else:  # pragma: no cover
                raise ValueError(f"unknown node kind {kind!r}")
            values[node["id"]] = value
            traced.append({**node, "value": value, **decision})
        return {
            "schema": "cpi-formula-trace-v1",
            "root": exported["root"],
            "output": values[exported["root"]],
            "nodes": traced,
        }

    def contrast_trace(
        self,
        baseline: Sequence[float] | Tensor,
        counterfactual: Sequence[float] | Tensor,
        feature_names: Sequence[str] | None = None,
        *,
        tolerance: float = 0.0,
    ) -> dict:
        """Trace the exact computation change between two input assignments."""
        before = self.trace(baseline, feature_names)
        after = self.trace(counterfactual, feature_names)
        changes = []
        for left, right in zip(before["nodes"], after["nodes"]):
            delta = float(right["value"] - left["value"])
            if abs(delta) > tolerance:
                changes.append({
                    "id": left["id"],
                    "kind": left["kind"],
                    "baseline": float(left["value"]),
                    "counterfactual": float(right["value"]),
                    "delta": delta,
                })
        return {
            "schema": "cpi-formula-contrast-v1",
            "baseline_output": float(before["output"]),
            "counterfactual_output": float(after["output"]),
            "output_delta": float(after["output"] - before["output"]),
            "changed_nodes": changes,
            "baseline_trace": before,
            "counterfactual_trace": after,
        }

    def delta_paths_to_output(self) -> int:
        """Count root→leaf paths that pass through at least one DIL (δ) node.

        This is the ``#paths from δ-gates to output`` count in the §5.3
        exposition. Counted over the DAG unrolled to paths (sharing is *not*
        collapsed here, because each distinct path is an independent
        error-accumulation lane). Constant (CONST) leaves and variable leaves
        both terminate a path.

        NB: ``quantize`` uses :meth:`scalar_path_count` instead — this δ-only
        count misses CONST rounding error and charges a path with two stacked
        dilations only once, so it is not a sound certificate multiplier.
        """
        memo_total: dict[int, int] = {}
        memo_delta: dict[int, int] = {}

        def counts(node: Node) -> tuple[int, int]:
            """(total paths under node, paths under node touching a δ)."""
            key = id(node)
            if key in memo_total:
                return memo_total[key], memo_delta[key]
            if not node.children:  # VAR or CONST leaf: one path, no δ yet
                memo_total[key], memo_delta[key] = 1, 0
                return 1, 0
            tot = 0
            dlt = 0
            for c in node.children:
                ct, cd = counts(c)
                tot += ct
                dlt += cd
            if node.kind == _DIL:
                # every path through this node now touches a δ
                dlt = tot
            memo_total[key], memo_delta[key] = tot, dlt
            return tot, dlt

        _, delta = counts(self.root)
        return delta

    def scalar_path_count(self) -> int:
        """Sum, over every quantized-scalar node (DIL or CONST), of the number
        of root→node paths reaching it.

        Each such (path, scalar-node) pair is one independent ε-error lane:
        rounding the scalar perturbs that node's value by ≤ ε (DIL: the child is
        ≤ 1; CONST: directly), every gate is 1-Lipschitz in each argument with
        in-spec DIL scalars ≤ 1, and sum-gates accumulate child errors
        additively. Unlike :meth:`delta_paths_to_output` this charges CONST
        leaves and charges a path once per scalar node on it (two stacked
        dilations = two lanes), so ``ε · scalar_path_count()`` is a sound
        output-error bound.
        """
        order = self.nodes()  # post-order: children before parents
        inpaths = {id(n): 0 for n in order}
        inpaths[id(self.root)] = 1
        total = 0
        for node in reversed(order):  # reverse post-order = parents first
            p = inpaths[id(node)]
            if node.kind in (_DIL, _CONST):
                total += p
            for c in node.children:
                inpaths[id(c)] += p
        return total

    def _root_path_counts(self) -> dict[int, int]:
        """Return the number of unrolled root-to-node paths for each DAG node."""
        order = self.nodes()
        counts = {id(node): 0 for node in order}
        counts[id(self.root)] = 1
        for node in reversed(order):
            for child in node.children:
                counts[id(child)] += counts[id(node)]
        return counts

    def _replace_dilations_with_zero(self, selected: set[int]) -> "FormulaDAG":
        """Replace selected DIL nodes by zero, preserving all other sharing."""
        rebuilt: dict[int, Node] = {}

        def rebuild(node: Node) -> Node:
            identity = id(node)
            cached = rebuilt.get(identity)
            if cached is not None:
                return cached
            if identity in selected:
                out = Node.constant(0.0)
            else:
                out = Node(
                    node.kind,
                    tuple(rebuild(child) for child in node.children),
                    var_index=node.var_index,
                    const=node.const,
                    scalar=node.scalar,
                )
            rebuilt[identity] = out
            return out

        return FormulaDAG(rebuild(self.root), self.n_inputs)

    def prune_small_scalars(
        self,
        error_budget: float,
    ) -> tuple["FormulaDAG", float, tuple[dict, ...]]:
        """Greedily remove DIL branches under a certified uniform error budget.

        Replacing ``DIL(r, phi)`` by zero changes that node by at most ``r``
        because ``phi`` is in ``[0, 1]``.  Every downstream connective is
        1-Lipschitz in each argument, so multiplying by the number of unrolled
        root-to-node paths and summing the selected costs is a valid global
        sup-norm bound.  The returned formula is simplified exactly after the
        approximate replacements.
        """
        if error_budget < 0.0:
            raise ValueError("error_budget must be non-negative")

        exact = self.simplify()
        path_counts = exact._root_path_counts()
        candidates: list[tuple[Node, float]] = []
        for node in exact.nodes():
            if node.kind != _DIL:
                continue
            scalar = float(node.scalar)
            if not 0.0 <= scalar <= 1.0:
                raise ValueError("certified pruning requires DIL scalars in [0, 1]")
            cost = scalar * path_counts[id(node)]
            if cost <= error_budget:
                candidates.append((node, cost))

        selected: set[int] = set()
        selected_rows: list[dict] = []
        spent = 0.0
        current = exact
        # Prefer the candidate that actually erases the most DAG after exact
        # cleanup; break ties toward the cheaper certificate contribution.
        while True:
            best: tuple[int, float, Node, FormulaDAG] | None = None
            for node, cost in candidates:
                if id(node) in selected or spent + cost > error_budget + 1e-15:
                    continue
                trial = exact._replace_dilations_with_zero(
                    selected | {id(node)}
                ).simplify()
                reduction = current.size() - trial.size()
                if reduction <= 0:
                    continue
                proposal = (reduction, -cost, node, trial)
                if best is None or proposal[:2] > best[:2]:
                    best = proposal
            if best is None:
                break
            reduction, neg_cost, node, current = best
            cost = -neg_cost
            selected.add(id(node))
            spent += cost
            selected_rows.append({
                "scalar": float(node.scalar),
                "root_paths": int(path_counts[id(node)]),
                "error_contribution": float(cost),
                "nodes_removed_at_step": int(reduction),
            })

        return current, float(spent), tuple(selected_rows)

    def compress(
        self,
        error_budget: float = 0.0,
        *,
        quantization_grids: Sequence[int] = (),
    ) -> FormulaCompression:
        """Find a compact exact-or-certified-approximate executable formula.

        ``error_budget=0`` performs only exact algebraic simplification.  With
        a positive budget, weak dilation branches may be pruned.  Optional DMV
        quantization grids are also evaluated, but accepted only when their
        conservative rounding certificate plus pruning certificate fits the
        same total budget.  The smallest certified candidate wins.
        """
        if error_budget < 0.0:
            raise ValueError("error_budget must be non-negative")
        if any(int(q) <= 0 for q in quantization_grids):
            raise ValueError("quantization grids must be positive integers")

        exact = self.simplify()
        pruned, prune_bound, rows = exact.prune_small_scalars(error_budget)
        best = FormulaCompression(
            formula=pruned,
            original_nodes=self.size(),
            exact_nodes=exact.size(),
            compressed_nodes=pruned.size(),
            uniform_error_bound=prune_bound,
            pruning_error_bound=prune_bound,
            quantization_error_bound=0.0,
            quantization_grid=None,
            pruned_scalars=rows,
        )

        for raw_q in quantization_grids:
            q = int(raw_q)
            quantized, quant_bound = exact.quantize(q)
            if quant_bound > error_budget + 1e-15:
                continue
            quantized = quantized.simplify()
            remaining = max(0.0, error_budget - quant_bound)
            candidate, candidate_prune_bound, candidate_rows = (
                quantized.prune_small_scalars(remaining)
            )
            total_bound = quant_bound + candidate_prune_bound
            report = FormulaCompression(
                formula=candidate,
                original_nodes=self.size(),
                exact_nodes=exact.size(),
                compressed_nodes=candidate.size(),
                uniform_error_bound=float(total_bound),
                pruning_error_bound=float(candidate_prune_bound),
                quantization_error_bound=float(quant_bound),
                quantization_grid=q,
                pruned_scalars=candidate_rows,
            )
            score = (report.compressed_nodes, report.uniform_error_bound)
            best_score = (best.compressed_nodes, best.uniform_error_bound)
            if score < best_score:
                best = report
        return best

    # -- I3: quantization to the decidable DMV fragment --------------------
    def quantize(self, q: int) -> tuple["FormulaDAG", float]:
        """Round every scalar to the nearest element of (1/q)ℤ ∩ [0,1].

        Returns ``(quantized_dag, error_bound)`` where ``error_bound`` is the
        §5.3-style additive bound ``ε · scalar_path_count()`` and ``ε = 1/(2q)``
        is the worst-case per-scalar rounding error on the (1/q)-grid.

        The quantized DAG denotes a *rational Łukasiewicz / DMV* term: decidable,
        NP-complete satisfiability, encodable as mixed-integer linear constraints.
        """
        if q <= 0:
            raise ValueError("q must be a positive integer grid resolution")

        rebuilt: dict[int, Node] = {}

        def snap(value: float) -> float:
            g = round(value * q) / q
            return min(1.0, max(0.0, g))

        def rebuild(node: Node) -> Node:
            key = id(node)
            if key in rebuilt:
                return rebuilt[key]
            new_children = tuple(rebuild(c) for c in node.children)
            new = Node(
                node.kind,
                new_children,
                var_index=node.var_index,
                const=None if node.const is None else snap(node.const),
                scalar=None if node.scalar is None else snap(node.scalar),
            )
            rebuilt[key] = new
            return new

        qdag = FormulaDAG(rebuild(self.root), self.n_inputs)
        eps = 1.0 / (2.0 * q)
        bound = eps * qdag.scalar_path_count()
        return qdag, bound

    def scalars_on_grid(self, q: int) -> bool:
        """True iff every DIL/CONST scalar is exactly on the (1/q)ℤ grid."""
        for node in self.nodes():
            for v in (node.scalar, node.const):
                if v is None:
                    continue
                if (Fraction(v).limit_denominator(10**9) * q).denominator != 1:
                    return False
        return True

    # -- I3: linear-arithmetic encoding ------------------------------------
    def to_milp(self) -> "MilpEncoding":
        """Emit a mixed-integer linear encoding of ``output = ⟦formula⟧(x)``.

        Variables: one continuous var per node (its activation in [0,1]) plus the
        ``n_inputs`` input vars. Constraints linearize each connective:

            NEG     y = 1 - c
            DIL     y = r · c
            CONST   y = b
            OSUM    y = min(1, Σc)        exact; one saturation binary δ
            OPROD   y = max(0, Σc-(k-1))  exact; one saturation binary δ
            MIN     y ≤ c_j ∀j ; y ≥ c_j - M·(1-b_j) ; Σb_j = 1   (exact min)
            MAX     y ≥ c_j ∀j ; y ≤ c_j + M·(1-b_j) ; Σb_j = 1   (exact max)

        See :meth:`MilpEncoding.clamped_sum` for the ⊕/⊙ rows. A child repeated
        among a node's arguments (e.g. the atom's shared ``D^{⊕M}``) enters the
        sum with its multiplicity. MIN/MAX use one selector binary per argument.
        """
        enc = MilpEncoding(self.n_inputs)
        var_name: dict[int, str] = {}

        def accum(names: list[str]) -> dict[str, float]:
            # repeated children must contribute their multiplicity, not
            # collapse to coefficient 1 via dict-comprehension dedup
            out: dict[str, float] = {}
            for v in names:
                out[v] = out.get(v, 0.0) + 1.0
            return out

        def emit(node: Node) -> str:
            key = id(node)
            if key in var_name:
                return var_name[key]
            child_vars = [emit(c) for c in node.children]
            y = enc.new_node_var()
            k = node.kind
            if k == _VAR:
                # tie node var to the input var
                enc.eq(y, {enc.input_var(node.var_index): 1.0}, 0.0)
                enc.define(y, "var", inputs=[enc.input_var(node.var_index)])
            elif k == _CONST:
                enc.eq(y, {}, node.const)
                enc.define(y, "const", const=node.const)
            elif k == _NEG:
                enc.eq(y, {child_vars[0]: -1.0}, 1.0)
                enc.define(y, "neg", inputs=child_vars)
            elif k == _DIL:
                enc.eq(y, {child_vars[0]: node.scalar}, 0.0)
                enc.define(y, "dil", inputs=child_vars, scalar=node.scalar)
            elif k == _OSUM:
                d = enc.clamped_sum(
                    y, accum(child_vars), const=0.0, lo=0.0, hi=1.0, side="hi"
                )
                enc.define(y, "osum", inputs=child_vars, sat=d)
            elif k == _OPROD:
                d = enc.clamped_sum(
                    y, accum(child_vars), const=-(len(child_vars) - 1),
                    lo=0.0, hi=1.0, side="lo",
                )
                enc.define(y, "oprod", inputs=child_vars,
                           const=-(len(child_vars) - 1), sat=d)
            elif k == _MIN:
                sels = enc.lattice(y, child_vars, is_min=True)
                enc.define(y, "min", inputs=child_vars, sels=sels)
            elif k == _MAX:
                sels = enc.lattice(y, child_vars, is_min=False)
                enc.define(y, "max", inputs=child_vars, sels=sels)
            else:  # pragma: no cover
                raise ValueError(f"unknown node kind {k!r}")
            var_name[key] = y
            return y

        enc.output = emit(self.root)
        return enc


# ---------------------------------------------------------------------------
# A deliberately tiny MILP container (no solver dependency)
# ---------------------------------------------------------------------------


@dataclass
class LinearConstraint:
    """``Σ coeffs·vars  <rel>  rhs`` with rel in {"<=", ">=", "=="}."""

    coeffs: dict[str, float]
    rel: str
    rhs: float


class MilpEncoding:
    """Plain container for the linear-arithmetic encoding.

    Solver-agnostic on purpose: this thrust only needs to (a) prove the encoding
    is well-formed and (b) check that, fixing the input vars, the unique feasible
    activation assignment reproduces ``denote``. A real verification pipeline
    would hand ``constraints`` to an MILP/SMT backend.
    """

    BIG_M = 1.0  # activations live in [0,1]; M=1 suffices for the lattice selectors

    def __init__(self, n_inputs: int):
        self.n_inputs = n_inputs
        self.constraints: list[LinearConstraint] = []
        self.node_vars: list[str] = []
        self.binary_vars: list[str] = []
        self.output: str | None = None
        # node var -> (op, dict of payload) so ``evaluate`` can replay the encoded
        # structure without a solver. The ``constraints`` list is the artifact a
        # real MILP/SMT backend would consume; ``node_def`` is its operational twin.
        self.node_def: dict[str, tuple[str, dict]] = {}
        self._node_counter = 0
        self._bin_counter = 0

    # -- variable factories -------------------------------------------------
    def input_var(self, i: int) -> str:
        return f"x{i}"

    def new_node_var(self) -> str:
        name = f"n{self._node_counter}"
        self._node_counter += 1
        self.node_vars.append(name)
        # box every activation to [0,1]
        self.constraints.append(LinearConstraint({name: 1.0}, ">=", 0.0))
        self.constraints.append(LinearConstraint({name: 1.0}, "<=", 1.0))
        return name

    def _new_binary(self) -> str:
        name = f"b{self._bin_counter}"
        self._bin_counter += 1
        self.binary_vars.append(name)
        return name

    def define(self, y: str, op: str, **payload) -> None:
        """Record how node var ``y`` is computed (for ``evaluate``)."""
        self.node_def[y] = (op, payload)

    def evaluate(self, x_values: Sequence[float]) -> dict[str, float]:
        """Forward-evaluate the encoded structure for fixed inputs.

        This is a stand-in for an MILP/SMT solve: it computes the *unique*
        feasible activation assignment implied by the constraints when the input
        vars are fixed, by replaying the recorded node definitions in
        topological order (node vars were created child-before-parent in
        ``to_milp``, so ascending creation order is a valid topo order). A real
        solver handed ``self.constraints`` must agree with this assignment.
        """
        vals: dict[str, float] = {f"x{i}": float(v) for i, v in enumerate(x_values)}
        for y in self.node_vars:  # creation order == topological order
            op, p = self.node_def[y]
            ins = [vals[v] for v in p.get("inputs", [])]
            if op == "var":
                vals[y] = ins[0]
            elif op == "const":
                vals[y] = float(p["const"])
            elif op == "neg":
                vals[y] = 1.0 - ins[0]
            elif op == "dil":
                vals[y] = float(p["scalar"]) * ins[0]
            elif op == "osum":
                vals[y] = min(1.0, sum(ins))
            elif op == "oprod":
                vals[y] = max(0.0, sum(ins) + float(p["const"]))
            elif op == "min":
                vals[y] = min(ins)
            elif op == "max":
                vals[y] = max(ins)
            else:  # pragma: no cover
                raise ValueError(f"unknown op {op!r}")
        return vals

    # -- constraint builders ------------------------------------------------
    def eq(self, y: str, coeffs: dict[str, float], const: float) -> None:
        """``y = Σ coeffs·vars + const``."""
        row = dict(coeffs)
        row[y] = row.get(y, 0.0) - 1.0
        self.constraints.append(LinearConstraint(row, "==", -const))

    def clamped_sum(
        self, y: str, coeffs: dict[str, float], const: float, lo: float, hi: float,
        side: str,
    ) -> str:
        """Exact ``y = clamp(s, lo, hi)`` for a one-sided clamp; returns the binary.

        ``s = Σ coeffs·vars + const``. ``side="hi"`` encodes ``y = min(hi, s)``
        (OSUM: the low clamp never binds, s ≥ 0); ``side="lo"`` encodes
        ``y = max(lo, s)`` (OPROD: the high clamp never binds, s − (k−1) ≤ 1).
        One indicator binary δ marks the clamp active; the big-Ms come from the
        [0,1] box on every child var, so ``s ∈ [s_min, s_max]``:

            side="hi":  y ≤ s ;  y ≥ s − (s_max−hi)·δ ;  y ≥ hi − (hi−s_min)·(1−δ)
            side="lo":  y ≥ s ;  y ≤ s + (lo−s_min)·δ ;  y ≤ lo + (s_max−lo)·(1−δ)

        δ=0 pins ``y = s`` (feasible only when s is inside the box); δ=1 pins
        ``y`` to the clamp bound (feasible only when the clamp is active), so
        the assignment is exact in both regimes. In particular a *saturated* ⊕
        is feasible — the earlier binary-free relaxation required ``y ≥ s``,
        which is infeasible against the box ``y ≤ 1`` whenever s > 1.
        """
        if side not in ("hi", "lo"):
            raise ValueError("side must be 'hi' or 'lo'")
        s_min = const + sum(c for c in coeffs.values() if c < 0)
        s_max = const + sum(c for c in coeffs.values() if c > 0)
        delta = self._new_binary()

        def row_minus_s(extra: dict[str, float]) -> dict[str, float]:
            row = {y: 1.0}
            for v, c in coeffs.items():
                row[v] = row.get(v, 0.0) - c
            row.update(extra)
            return row

        if side == "hi":
            m_sat = max(0.0, s_max - hi)
            m_un = max(0.0, hi - s_min)
            self.constraints.append(LinearConstraint(row_minus_s({}), "<=", const))
            self.constraints.append(
                LinearConstraint(row_minus_s({delta: m_sat}), ">=", const)
            )
            self.constraints.append(
                LinearConstraint({y: 1.0, delta: -m_un}, ">=", hi - m_un)
            )
        else:
            m_sat = max(0.0, lo - s_min)
            m_un = max(0.0, s_max - lo)
            self.constraints.append(LinearConstraint(row_minus_s({}), ">=", const))
            self.constraints.append(
                LinearConstraint(row_minus_s({delta: -m_sat}), "<=", const)
            )
            self.constraints.append(
                LinearConstraint({y: 1.0, delta: m_un}, "<=", lo + m_un)
            )
        return delta

    def lattice(self, y: str, child_vars: Sequence[str], is_min: bool) -> list[str]:
        """Exact ``y = min/ max(child_vars)``; returns the selector binaries.

        One binary per child; the *selected* child (``sel=1``) carries the tight
        side of the bound, all others are slackened by M, and ``Σ sel = 1``.
        """
        if not child_vars:
            raise ValueError("lattice needs ≥1 argument")
        selectors = [self._new_binary() for _ in child_vars]
        for c, sel in zip(child_vars, selectors):
            if is_min:
                # y ≤ c for all; y ≥ c − M·(1−sel), tight on the selected one
                self.constraints.append(LinearConstraint({y: 1.0, c: -1.0}, "<=", 0.0))
                self.constraints.append(
                    LinearConstraint(
                        {y: 1.0, c: -1.0, sel: -self.BIG_M}, ">=", -self.BIG_M
                    )
                )
            else:
                # y ≥ c for all; y ≤ c + M·(1−sel), tight on the selected one
                self.constraints.append(LinearConstraint({y: 1.0, c: -1.0}, ">=", 0.0))
                self.constraints.append(
                    LinearConstraint(
                        {y: 1.0, c: -1.0, sel: self.BIG_M}, "<=", self.BIG_M
                    )
                )
        # exactly one argument is selected as the achieved min/max
        self.constraints.append(
            LinearConstraint({s: 1.0 for s in selectors}, "==", 1.0)
        )
        return selectors

    # -- introspection ------------------------------------------------------
    def summary(self) -> dict[str, int]:
        return {
            "inputs": self.n_inputs,
            "node_vars": len(self.node_vars),
            "binary_vars": len(self.binary_vars),
            "constraints": len(self.constraints),
        }
