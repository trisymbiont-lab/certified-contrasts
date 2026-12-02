"""A zero label must not hide changes to a delivered contrast or its evidence."""
import copy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'paper/reproducibility'))
from rational_contrast import Q, const, norm, prune, size, to_dict
from verify_rational_certificates import verify


@pytest.fixture
def certificate(tmp_path):
    branch=Q('DIL',(Q('VAR',index=0),),F(1,4))
    c=Q('OSUM',(const(F(1,4)),branch))
    t=Q('OSUM',(const(F(1,2)),branch))
    reduced=prune(c,t,control_scale=2,treated_scale=2,width=1)
    assert reduced['deletions']
    formula=lambda q:{**to_dict(q),'n_inputs':1,'feature_names':['x']}
    program={'control_formula':formula(c),'treated_formula':formula(t),'target_scale':2.}
    source={'variant':'fixture','seed':42,'correction':{},
        'diagnostics':{'promotion_accepted':False},
        'folds':[{'fold':i,'program':program,'outcome_offset':5.} for i in range(3)]}
    path=tmp_path/'source.json';path.write_text(json.dumps(source))
    fold={'control_scale':'2','treated_scale':'2','control_offset':'5','treated_offset':'5',
        'contrast_offset':'0','before':reduced['before'],'after':reduced['after'],'bound':'0',
        'control':to_dict(reduced['control']),'treated':to_dict(reduced['treated']),
        'deletions':reduced['deletions']}
    return {'source':str(path),'signatures':{'program':hashlib.sha256(path.read_bytes()).hexdigest()},
        'variant':'fixture','seed':42,'architecture':'s','ensemble_weight':'1/3',
        'correction':{},'correction_accepted':False,'domain':{'lower':'0','upper':'1','width':1},
        'feature_names':['x'],'folds':[copy.deepcopy(dict(fold,fold=i)) for i in range(3)],
        'base_nodes_before':size(norm(c),norm(t)),
        'base_nodes_after':size(reduced['control'],reduced['treated']),'raw_analytic_bound':'0'}


def test_valid_saved_evidence_replays(certificate):
    assert verify(certificate)==3


@pytest.mark.parametrize('change',[
    lambda r:r.update(ensemble_weight='1/2'),
    lambda r:r.update(correction={'unexpected_intercept':1.}),
    lambda r:r.update(feature_names=['different_covariate']),
    lambda r:r['folds'][0].update(control_scale='3'),
    lambda r:r['folds'][0].update(treated_offset='6'),
    lambda r:r['folds'][0]['deletions'][0].update(control_sensitivity='2'),
    lambda r:r['folds'][0].update(treated=to_dict(const(F(3,4)))),
])
def test_corrupted_explanation_is_rejected_despite_zero_bound(certificate,change):
    change(certificate)
    assert certificate['raw_analytic_bound']=='0'
    with pytest.raises(AssertionError):verify(certificate)


def test_changed_source_is_rejected(certificate):
    path=Path(certificate['source']);path.write_text(path.read_text()+' ')
    with pytest.raises(AssertionError):verify(certificate)
