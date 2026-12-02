"""One record-selection policy for the paper's synthetic comparisons.

Deduplicate gap fills, restrict IHDP to the actual lexicographic 202,
and take crossfit results only from three-fold reruns. Never mix CF5 and CF3.
No fitting, plotting, or file writing occurs on import.
"""
import collections
import glob
import hashlib
import json
from pathlib import Path
import numpy as np

CANONICAL = set(sorted(f"ihdp_sim_{i:03d}" for i in range(1, 1001))[:202])
SUITES = (
    "main-track-factual-v3", "main-track-factual-v3-post-ihdp",
    "presearch-ihdp", "presearch-acic", "presearch-twins",
    "twins-multiseed-v1", "acic-foldclamp-gapfill", "acic-presearch-gapfill",
    "ihdp-sim201-gapfill", "paper-alignment-symbolic-gapfill", "paper-alignment-t-factorial",
)
CROSSFIT_SUITES = ("ihdp-crossfit-k3-full", "acic-crossfit-k3-full", "twins-crossfit-k3")


def load_panel():
    runs, meta = collections.defaultdict(dict), {}
    for suite, cf in [(s, False) for s in SUITES] + [(s, True) for s in CROSSFIT_SUITES]:
        for path in sorted(glob.glob(f"results/{suite}/runs/*.json")):
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            if d.get("status") != "succeeded" or d.get("dataset") not in {"ihdp", "acic_2018", "twins"}:
                continue
            model, ds = d["model"], d["dataset"]
            if ("crossfit" in model) != cf:
                continue
            if cf and d["model_config"].get("crossfit_folds") != 3:
                raise ValueError(f"Non-CF3 record in canonical crossfit suite: {path}")
            if ds == "ihdp" and d["variant"] not in CANONICAL:
                continue
            d = {**d, "paper_source_path": path.replace("\\", "/")}
            runs[(ds, model)][(d["variant"], d.get("seed"))] = d
            meta[(ds, d["variant"])] = d
    # A completed audit activates this fixed repair as one indivisible batch.
    # Do not select replacements according to their prediction errors.
    repair = Path('results/acic-screen48-alignment-v1/replacement_audit.json')
    if repair.exists():
        audit = json.loads(repair.read_text())
        assert audit['complete'] and audit['n'] == len(audit['records']) == 4
        config_path = Path(audit['config'])
        assert hashlib.sha256(config_path.read_bytes()).hexdigest() == audit['config_sha256']
        fixed_config = json.loads(config_path.read_text())['model_config']
        expected = {(v,m) for v in ('71238760fc594400978c7483ae5f5184', '77c2dc7251d64d15b907ce36a9854d5c')
                    for m in ('cpi.factual.system.additive', 'cpi.factual.system.treatment_gated')}
        assert {(r['variant'],r['model']) for r in audit['records']} == expected
        for r in audit['records']:
            path = Path(r['replacement'])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r['replacement_sha256'], path
            d = json.loads(path.read_text())
            assert d['status'] == 'succeeded' and d['seed'] == 42
            assert d['dataset'] == 'acic_2018' and (d['variant'],d['model']) == (r['variant'],r['model'])
            assert d['model_config']['symbolic_max_features'] == 48
            assert d['model_config'] == fixed_config[d['model']]
            assert hashlib.sha256(Path(d['prediction_path']).read_bytes()).hexdigest() == r['prediction_sha256']
            d['paper_source_path'] = path.as_posix()
            runs[('acic_2018', d['model'])][(d['variant'],42)] = d
            meta[('acic_2018', d['variant'])] = d
    het = {v for (ds, v), d in meta.items()
           if ds == "acic_2018" and (d.get("true_tau_std_train") or 0) > 1e-6}
    return runs, meta, het


def values(runs, dataset, model, metric="pehe", subset=None, normalize=True):
    out = []
    for (v, _), d in sorted(runs.get((dataset, model), {}).items()):
        if subset is not None and v not in subset:
            continue
        value = d.get(metric)
        if value is None or not np.isfinite(value):
            continue
        if normalize:
            sd = d.get("outcome_std_train")
            if not sd:
                continue
            value /= sd
        out.append(float(value))
    return sorted(out)


def boot_ci(values_, n=20000, seed=0):
    v = np.asarray(sorted(x for x in values_ if x is not None and np.isfinite(x)), float)
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    medians = np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1)
    return tuple(float(x) for x in np.percentile(medians, [2.5, 97.5]))
