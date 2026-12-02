"""Low-level decomposition, variable roles, and bounded float-graph pruning.

These utilities take FormulaDAG objects. For deployment certificates prefer
LogicS/LogicT/CrossFittedLogic.prune(), which handles scales and exact replay.
Variable roles describe the fitted computation, not a causal discovery DAG.
"""
from ._core.contrast_interpretation import (
    decompose_arms, decompose_ensemble, profile_variable_roles,
    prune_for_contrast, prune_ensemble_for_contrast,
)
__all__ = ["decompose_arms", "decompose_ensemble", "profile_variable_roles",
           "prune_for_contrast", "prune_ensemble_for_contrast"]

