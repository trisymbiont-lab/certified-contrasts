"""Run after installation: python examples/quickstart.py."""
import numpy as np
import torch
from logic_cate import LogicS, LogicConfig, SymbolicRegressor, SymbolicConfig


def main():
    torch.set_num_threads(1)  # Example-specific; the library leaves thread policy alone.
    rng = np.random.default_rng(42)
    X = rng.uniform(size=(400, 5))
    t = rng.integers(0, 2, len(X))
    y = X[:, 0] + t*(0.2 + 0.5*X[:, 1]) + rng.normal(0, 0.1, len(X))
    model = LogicS(config=LogicConfig(epochs=30, restarts=1), random_state=42)
    model.fit(X[:300], t[:300], y[:300])
    exported = model.export()
    pruned = exported.prune()
    np.testing.assert_allclose(exported.predict(X[300:]), pruned.predict(X[300:]), atol=1e-12)
    print("Logic mean predicted effect:", model.predict(X[300:]).mean())
    print("Base nodes:", pruned.nodes_before, "->", pruned.nodes_after)
    print("Certificate:", pruned.verify())
    sr = SymbolicRegressor(config=SymbolicConfig(max_terms=2), random_state=42)
    sr.fit(X[:300], t[:300], y[:300])
    print("Restricted SR mean predicted effect:", sr.predict(X[300:]).mean())
    print("SR selected:", [e.name for e in sr.search_.correction.expressions])
    print("SR accepted:", sr.search_.accepted)


if __name__ == "__main__":
    main()

