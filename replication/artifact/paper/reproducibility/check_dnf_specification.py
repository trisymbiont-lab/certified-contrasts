"""Check the manuscript DNF forward equations against the implementation.

Uses independent NumPy evaluation, exact mask-cardinality checks, gradient
recruitment checks, and compiled denotation. No model fitting or test outcomes.
"""
import inspect
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, "src")
from causal_predicate_invention.network import LearnableMaskDNFBlock
from causal_predicate_invention.dnf_sem import _initialize_block, fit_rmv_dnf_node

results = []
torch.set_num_threads(1)
for arch, d in (("S", 26), ("T arm", 25)):
    for C, K in ((8, 2), (16, 4)):
        required = torch.zeros(C, d, dtype=torch.bool)
        polarity = torch.zeros(C, d, dtype=torch.int8)
        if arch == "S":
            required[:2, -1] = True
            polarity[0, -1], polarity[1, -1] = 1, -1
        block = LearnableMaskDNFBlock(d, C, K, straight_through=True, tau_sel=.5,
                                     required_literals=required, literal_polarities=polarity,
                                     expert_min_weight=.05)
        _initialize_block(block, seed=42)
        # Production training stores float32 weights. Evaluate those exact
        # stored coefficients in float64 to isolate algebra from accumulation.
        block.double()
        rng = np.random.default_rng(13)
        x = rng.uniform(size=(257, d))
        if arch == "S":
            x[:, -1] = rng.integers(0, 2, size=len(x))
        xt = torch.tensor(x, dtype=torch.float64)
        mask = block.gate_matrix().detach().numpy()
        assert set(np.unique(mask)) <= {0., 1.}
        np.testing.assert_array_equal(mask.sum(axis=1), np.full(C, K))
        weights = np.stack([block.effective_clause_weights(c).detach().numpy() for c in range(C)])
        literal = np.where(weights[None, :, :] >= 0, x[:, None, :], 1-x[:, None, :])
        clauses = np.clip(1-(mask[None, :, :]*np.abs(weights)[None, :, :]*(1-literal)).sum(axis=2), 0, 1)
        gamma = np.maximum(block.heads[0].w_raw.detach().numpy(), 0)
        expected = np.clip(clauses @ gamma, 0, 1)
        actual = block(xt)[:, 0]
        np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-12, rtol=0)
        actual.sum().backward()
        grad = block.sel_logits.grad.detach().numpy()
        assert np.isfinite(grad).all() and np.any(np.abs(grad[mask == 0]) > 0)
        if arch == "S":
            assert mask[0,-1] == mask[1,-1] == 1
            assert weights[0,-1] >= .05 and weights[1,-1] <= -.05
        count = sum(p.numel() for p in block.parameters())
        assert count == 2*C*d+C
        block.harden()
        block.set_straight_through(False)
        block.eval()
        compiled = block.compile()[0].denote(xt).detach().numpy()
        np.testing.assert_allclose(compiled, expected, atol=1e-12, rtol=0)
        results.append({"architecture": arch, "clauses": C, "top_k": K,
                        "input_dimension": d, "parameters": count,
                        "max_forward_gap": float(np.max(np.abs(expected-actual.detach().numpy()))),
                        "max_compiled_gap": float(np.max(np.abs(expected-compiled))),
                        "unselected_logits_receive_gradient": True})
defaults = inspect.signature(fit_rmv_dnf_node).parameters
expected_defaults = {"batch_size":256, "weight_decay":1e-4, "l1_weight":1e-4,
                     "load_balance_weight":.01, "selection_temperature":.5, "clause_dropout":0.}
for name, value in expected_defaults.items():
    assert defaults[name].default == value
optimizer = inspect.signature(torch.optim.AdamW).parameters
assert optimizer["betas"].default == (.9,.999) and optimizer["eps"].default == 1e-8
Path("paper/dnf_specification_audit.json").write_text(json.dumps(
    {"source": ["network.py:LearnableMaskDNFBlock", "units.py:SignedRieszAnd/RieszOr",
                "dnf_sem.py:fit_rmv_dnf_node"],
     "shared_defaults":expected_defaults, "cases":results}, indent=2)+"\n")
print("PASS: main-text DNF equations, hard top-K masks, required treatment polarities,")
print("      recruitment gradients, parameter counts, compilation, and training defaults.")
print(json.dumps(results, indent=2))
