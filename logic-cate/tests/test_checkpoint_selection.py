"""Checkpoint quality must not be limited by the early-stopping tolerance."""
import numpy as np
import pytest
from logic_cate._core import dnf_sem


@pytest.mark.parametrize("loss_scale", [1.0, 1e-6])
def test_best_checkpoint_across_restarts_below_patience_tolerance(monkeypatch, loss_scale):
    rng = np.random.default_rng(18)
    x = rng.uniform(size=(24, 3)).astype(np.float32)
    y = (0.2 + 0.3*x[:, 0]).astype(np.float32)
    losses = np.array([6.7, 0.58, 2.0, 1.0, 0.4, 0.4])*loss_scale
    predictions = []

    def validation_loss(target, prediction, sample_weight=None):
        index = len(predictions)
        predictions.append(prediction.copy())
        return float(losses[index])

    monkeypatch.setattr(dnf_sem, "_mse", validation_loss)
    result = dnf_sem.fit_rmv_dnf_node(
        x, y, x, y, n_clauses=2, predicates_per_clause=2,
        epochs=3, max_restarts=2, validation_interval=1, patience=20,
        objective="mse", selection_metric="mse", allow_soft_targets=True,
        allow_continuous_predictors=True, class_balanced=False, seed=7,
    )
    assert len(predictions) == 6
    assert result.validation_mse == pytest.approx(losses[4], rel=1e-12, abs=0)
    # Check the actual returned weights, not just the recorded best metric.
    np.testing.assert_allclose(result.predict_proba(x), predictions[4], rtol=0, atol=1e-7)
