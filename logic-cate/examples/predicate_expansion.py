"""Explicit composition of symbolic discovery, acceptance, and a new logic fit."""
import numpy as np
import torch
from logic_cate import LogicS, LogicConfig, PredicateTransformer, SymbolicConfig, search_correction


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(4)
    X = rng.uniform(size=(600, 4))  # Already unit-box covariates.
    t = np.tile([0, 1], 300)
    y = X[:, 0] + t*np.sin(np.pi*X[:, 1]) + rng.normal(0, .1, 600)
    train, valid, discover, accept, test = [slice(a, b) for a,b in
                                          [(0,240),(240,320),(320,440),(440,520),(520,600)]]
    cfg = LogicConfig(epochs=20, restarts=1)
    base = LogicS(config=cfg, preprocess=False).fit(X[train], t[train], y[train],
                         validation_data=(X[valid], t[valid], y[valid]))
    po = base.predict_potential_outcomes(X[discover])
    search = search_correction(X[discover], t[discover], y[discover], po.mu0, po.mu1,
                               config=SymbolicConfig(max_terms=2, folds=3))
    # A discovery expression is a proposal. Fit a new circuit and assess it
    # on acceptance rows that were used by neither fitting nor symbolic search.
    transform = PredicateTransformer(search.correction.expressions).fit(X[train])
    expanded = LogicS(config=cfg, preprocess=False).fit(
        transform.transform(X[train]), t[train], y[train],
        validation_data=(transform.transform(X[valid]), t[valid], y[valid]))
    base_loss = np.mean((base.predict_outcome(X[accept], t[accept])-y[accept])**2)
    new_loss = np.mean((expanded.predict_outcome(transform.transform(X[accept]), t[accept])-y[accept])**2)
    accepted = search.accepted and new_loss < base_loss
    print("Vocabulary refit accepted:", accepted)
    chosen = expanded if accepted else base
    test_X = transform.transform(X[test]) if accepted else X[test]
    print("Mean held-out fitted effect:", chosen.predict(test_X).mean())
    # If accepted, this certificate's inputs are the expanded features.
    print("New contrast certificate:", chosen.prune().verify())


if __name__ == "__main__":
    main()
