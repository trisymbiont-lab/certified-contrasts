"""Paper-facing model names. Historical run IDs deliberately remain unchanged.

An ID identifies a mechanism, not its configuration or evaluation population.
Always label crossfit fold count and report the configuration profile separately.
"""
BASE = "cpi.factual.logic"
ADDITIVE = "cpi.factual.system.additive"
SCF = "cpi.factual.s.crossfit.system.additive"
TCF = "cpi.factual.t.crossfit.system.additive"

NAMES = {
    "zero": "Zero effect", "constant": "Constant ATE",
    "s.ridge": "S-Ridge", "t.ridge": "T-Ridge", "r.ridge": "R-Ridge",
    "s.rf": "S-RF", "t.rf": "T-RF", "r.rf": "R-RF", "x.rf": "X-RF",
    "dr.rf": "DR-RF", "r.xgb": "R-XGB", "t.histgb": "T-HistGB", "t.mlp": "T-MLP",
    "grf.causal_forest": "Causal Forest", "torch.tarnet": "TARNet",
    "torch.dragonnet": "DragonNet", "torch.dragonnet.tarreg": "DragonNet + TARReg",
    BASE: "Logic-S", ADDITIVE: "Logic-S + correction",
    "cpi.factual.system.treatment_gated": "Logic-S + arm predicates",
    "cpi.factual.t.logic": "Logic-T",
    "cpi.factual.t.system.additive": "Logic-T + correction",
    SCF: "Logic-S + correction", TCF: "Logic-T + correction",
    "sparse_linear": "Sparse linear (R-learner)",
    "symbolic_dr": "SR-DR (5k)", "symbolic_gp": "SR-DR (5k)",
    "symbolic_dr_2k": "SR-DR (2k)",
}


def model_name(model, folds=None, profile=None):
    name = NAMES.get(model, model)
    if "crossfit" in model:
        name += f" (CF{folds})" if folds is not None else " (crossfit)"
    if profile:
        name += f" [{profile}]"
    return name


def tex_name(model, folds=None, profile=None, bold=False):
    name = model_name(model, folds, profile)
    return r"\textbf{" + name + "}" if bold else name


# Order is shared by the synthetic tables and accuracy figure.
EXTERNAL_MODELS = (
    "zero", "constant", "s.ridge", "t.ridge", "r.ridge", "s.rf", "t.rf",
    "r.rf", "x.rf", "dr.rf", "r.xgb", "t.histgb", "t.mlp",
    "grf.causal_forest", "torch.tarnet", "torch.dragonnet", "torch.dragonnet.tarreg",
)
LOGIC_MODELS = (BASE, ADDITIVE, "cpi.factual.system.treatment_gated", SCF, TCF)
PANEL_MODELS = EXTERNAL_MODELS + LOGIC_MODELS
