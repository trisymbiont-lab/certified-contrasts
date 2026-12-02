"""Validate and activate all four fixed ACIC feature-screen repairs together."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('results/acic-screen48-alignment-v1')
MODELS = ('cpi.factual.system.additive', 'cpi.factual.system.treatment_gated')
VARIANTS = ('71238760fc594400978c7483ae5f5184', '77c2dc7251d64d15b907ce36a9854d5c')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    config_path = Path('configs/acic-screen48-alignment-v1.json')
    config = json.loads(config_path.read_text())
    expected = {(v, m) for v in VARIANTS for m in MODELS}
    old, new = {}, {}
    for root, target in ((Path('results/acic-foldclamp-gapfill'), old), (ROOT, new)):
        for path in (root/'runs').glob('*.json'):
            row = json.loads(path.read_text())
            key = row.get('variant'), row.get('model')
            if key in expected:
                assert key not in target, key
                assert row['status'] == 'succeeded', (path, row.get('error'))
                target[key] = path, row
    assert set(old) == set(new) == expected, 'All four successful repairs are required.'
    rows = []
    for key in sorted(expected):
        old_path, before = old[key]
        new_path, after = new[key]
        assert before['model_config']['symbolic_max_features'] == 24
        assert after['model_config'] == {**before['model_config'], 'symbolic_max_features':48}
        assert after['model_config'] == config['model_config'][key[1]]
        for field in ('seed', 'split_hash', 'outcome_std_train', 'n_rows', 'dataset_metadata'):
            assert before[field] == after[field], (key, field)
        with np.load(before['prediction_path']) as b, np.load(after['prediction_path']) as a:
            for field in ('test_index', 'true_tau'):
                np.testing.assert_array_equal(b[field], a[field])
            assert np.isfinite(a['tau']).all()
            error = a['tau'] - a['true_tau']
            np.testing.assert_allclose(np.sqrt(np.mean(error**2)), after['pehe'], rtol=1e-10)
            np.testing.assert_allclose(abs(error.mean()), after['ate_error'], rtol=1e-10)
            if 'mu0' in a and 'mu1' in a:
                np.testing.assert_allclose(a['mu1']-a['mu0'], a['tau'], atol=1e-6, rtol=1e-5)
        rows.append({'variant':key[0], 'model':key[1],
                     'original':old_path.as_posix(), 'original_sha256':digest(old_path),
                     'replacement':new_path.as_posix(), 'replacement_sha256':digest(new_path),
                     'prediction':after['prediction_path'], 'prediction_sha256':digest(after['prediction_path']),
                     'old_pehe_norm':before['pehe']/before['outcome_std_train'],
                     'new_pehe_norm':after['pehe']/after['outcome_std_train'],
                     'old_ate_error_norm':before['ate_error']/before['outcome_std_train'],
                     'new_ate_error_norm':after['ate_error']/after['outcome_std_train']})
    audit = {'complete':True, 'n':4, 'config':str(config_path), 'config_sha256':digest(config_path),
             'selection':'All four off-profile cells replaced, regardless of predictive performance.',
             'change':'symbolic_max_features: 24 -> 48; fixed seed, test rows, scales and all other settings.',
             'implementation':'Current optimized implementation; originals remain archived.', 'records':rows}
    target = ROOT/'replacement_audit.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(audit, indent=2)+'\n')
    temporary.replace(target)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__': main()
