"""§3.0 Primitive gates as composable, differentiable ops.

These are the structured counterparts to ``reference.py``. By default the gates
use the hard clamp (``torch.clamp``), whose subgradient is the paper's §6
prescription:

    ∂(δ_r x)/∂r = x          ∂(δ_r x)/∂x = r
    ∂(x ⊕ y)/∂x = 1[x+y < 1]
    ∂(x ⊙ y)/∂x = 1[x+y > 1]

``straight_through=True`` switches to ``val_clamp``, the gradient-transparent
clamp (§6 dead-zone mitigation iii). ``val_clamp`` is copied from
``torchlogic.utils.operations`` so this thrust has no import dependency on the
production package while staying bit-compatible with how the shipped wLL blocks
clamp.
"""

from __future__ import annotations

import torch
from torch import Tensor


def val_clamp(x: Tensor, _min: float = 0.0, _max: float = 1.0) -> Tensor:
    """Gradient-transparent clamp to [_min, _max].

    Forward is an ordinary clamp; backward passes the gradient through unchanged
    *everywhere* — including the saturated region, since the clamp corrections
    are detached. That transparency is the point: it matches the shipped
    Łukasiewicz blocks (see ``reproduce/torchlogic/utils/operations.py``).
    """
    clamp_min = (x.detach() - _min).clamp(max=0)
    clamp_max = (x.detach() - _max).clamp(min=0)
    return x - clamp_max - clamp_min


def sigma01(t: Tensor, straight_through: bool = False) -> Tensor:
    """Hard sigmoid ``σ01(t) = min(1, max(0, t))``.

    Default uses the hard subgradient (``torch.clamp``); ``straight_through=True``
    gives the gradient-transparent variant (see module note).
    """
    return val_clamp(t, 0.0, 1.0) if straight_through else t.clamp(0.0, 1.0)


# By default the gates use the *hard* subgradient the paper prescribes in §6:
#
#     ∂(x ⊕ y)/∂x = 1[x+y < 1]      ∂(x ⊙ y)/∂x = 1[x+y > 1]
#
# i.e. plain ``torch.clamp``, which zeroes the gradient in the saturated region.
# Passing ``straight_through=True`` instead routes through ``val_clamp`` to get
# gradient-transparent clamping — the §6 "dead zones" mitigation (iii) and the
# behaviour the shipped wLL blocks use. Forward values are identical either way,
# so I1 (term exactness) does not depend on this switch.


def dil(r: float | Tensor, x: Tensor) -> Tensor:
    """Dilation ``∇_r x = r·x``. In-spec ``r ∈ [0,1]`` but not enforced here."""
    return r * x


def osum(*xs: Tensor, straight_through: bool = False) -> Tensor:
    """Strong disjunction ``⊕`` = ``min(1, Σ xs)``."""
    total = xs[0]
    for t in xs[1:]:
        total = total + t
    return val_clamp(total, _max=1.0, _min=0.0) if straight_through else total.clamp(max=1.0)


def oprod(*xs: Tensor, straight_through: bool = False) -> Tensor:
    """Strong conjunction ``⊙`` = ``max(0, Σ xs - (n-1))``."""
    total = xs[0]
    for t in xs[1:]:
        total = total + t
    shifted = total - (len(xs) - 1)
    return val_clamp(shifted, _min=0.0, _max=1.0) if straight_through else shifted.clamp(min=0.0)


def neg(x: Tensor) -> Tensor:
    """Negation ``¬x = 1 - x``."""
    return 1.0 - x


def osum_power(x: Tensor, k: int, straight_through: bool = False) -> Tensor:
    """``x^{⊕k}`` = k-fold ⊕-power = ``min(1, k·x)`` (general-weight helper, §3.2)."""
    kx = k * x
    return val_clamp(kx, _max=1.0, _min=0.0) if straight_through else kx.clamp(max=1.0)


__all__ = [
    "val_clamp",
    "sigma01",
    "dil",
    "osum",
    "oprod",
    "neg",
    "osum_power",
]
