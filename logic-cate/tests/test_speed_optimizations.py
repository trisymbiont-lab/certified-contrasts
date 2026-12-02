"""Semantic regressions for affine DNF and fold-local candidate projections."""
import copy
import numpy as np
import pytest
import torch
from sklearn.model_selection import StratifiedKFold
from logic_cate._core.network import LearnableMaskDNFBlock
from logic_cate._core.predicate_invention import (
    restricted_expression_library, _projected_factual_candidate_scores,
    _factual_candidate_fold_loss,
)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_affine_forward_ste_and_compiler_match_clause_reference(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.manual_seed(17)
    required = torch.zeros(8, 9, dtype=torch.bool)
    required[0, :3] = True
    polarities = torch.zeros_like(required, dtype=torch.int8)
    polarities[0, 0] = 1; polarities[0, 1] = -1
    block = LearnableMaskDNFBlock(9, 8, 3, required_literals=required,
                                 literal_polarities=polarities).to(device)
    with torch.no_grad():
        block.sel_logits.normal_()
        for clause in block.clauses:
            clause.w.uniform_(-.5, .5)
            clause.w[-1] = 0
    reference = copy.deepcopy(block)
    x = torch.rand(37, 9, device=device)
    mask = reference.gate_matrix()
    acts = torch.stack([reference._signed_and(reference.clauses[c], x, mask[c],
                       weights=reference.effective_clause_weights(c)) for c in range(8)], dim=-1)
    expected = torch.stack([head(acts) for head in reference.heads], dim=-1)
    actual = block(x)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    target = torch.rand_like(actual)
    (actual-target).square().sum().backward()
    (expected-target).square().sum().backward()
    for p, q in zip(block.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-5)
    block.harden()
    with torch.no_grad():
        torch.testing.assert_close(block(x)[:, 0], block.compile()[0].denote(x), atol=2e-6, rtol=2e-6)


def test_constraint_cache_tracks_inplace_changes_and_checkpoint_load():
    block = LearnableMaskDNFBlock(5, 2, 2)
    with torch.no_grad():
        block.sel_logits.copy_(torch.tensor([[5., 4., 3., 2., 1.]]).expand(2, -1))
    assert block.hard_mask()[0].tolist() == [0, 1]
    block.required_literals[0, 4] = True
    block.forbidden_literals[0, 0] = True
    block.literal_polarities[0, 4] = -1
    assert block.hard_mask()[0].tolist() == [4, 1]
    block.project_logic_constraints_()
    assert block.clauses[0].w[4] < 0
    state = block.state_dict()
    assert not any(key.startswith('_') for key in state)
    restored = LearnableMaskDNFBlock(5, 2, 2)
    restored.hard_mask()  # populate the cache before loading different constraints
    restored.load_state_dict(state)
    torch.testing.assert_close(restored.hard_mask(), block.hard_mask())
    restored.double()
    assert restored.hard_mask()[0].tolist() == [4, 1]
    with torch.inference_mode():
        other = LearnableMaskDNFBlock(5, 2, 2)
        assert torch.isfinite(other(torch.rand(3, 5))).all()


@pytest.mark.parametrize('dependent', [False, True])
def test_projected_candidate_scores_match_original_svd_with_weights(dependent):
    rng = np.random.default_rng(8)
    x = rng.uniform(size=(100, 3))
    x[:, 2] = (x[:, 2] > .5).astype(float)  # tied binary powers
    if dependent:
        x[:, 1] = x[:, 0]
    a = np.arange(100) % 2
    y = x[:, 0]**2 + a*x[:, 1] + rng.normal(0, .01, 100)
    weight = rng.uniform(.1, 2, 100); weight[::7] = 0
    expressions = restricted_expression_library(3)
    values = {e: e.evaluate(x) for e in expressions}
    selected = [expressions[0], expressions[5]] if dependent else [expressions[0]]
    splits = tuple(StratifiedKFold(3, shuffle=True, random_state=42).split(x, a))
    scores = _projected_factual_candidate_scores(values, selected, y, a, weight, splits, 1e-5)
    expected = []
    for score in scores:
        trial = np.column_stack([values[e] for e in [*selected, score.expression]])
        loss = np.mean([_factual_candidate_fold_loss(trial, y, a, weight, tr, va) for tr, va in splits])
        np.testing.assert_allclose(score.cross_validated_loss, loss, atol=1e-9, rtol=1e-7)
        complexity = sum(e.complexity for e in [*selected, score.expression])
        expected.append((loss+1e-5*complexity, score.expression.name))
    winner = min(scores, key=lambda s: (s.penalized_score, s.expression.name))
    assert winner.expression.name == min(expected)[1]
