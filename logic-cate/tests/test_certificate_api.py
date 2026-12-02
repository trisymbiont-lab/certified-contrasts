from copy import deepcopy
from fractions import Fraction as F
import numpy as np
import pytest
from logic_cate import ContrastProgram, CertifiedContrast
from logic_cate._core.rational import Q, const, to_dict
from logic_cate.pruning import _digest


def program(control_scale=2, treated_scale=2):
    shared=Q("DIL",(Q("VAR",index=0),),F(1,4))
    c=Q("OSUM",(const(F(1,4)),shared))
    t=Q("OSUM",(const(F(1,2)),shared))
    return ContrastProgram({"schema":"logic-cate-program-v1","kind":"t","n_features":1,
        "feature_names":["age"],"preprocessing":None,"domain":"preprocessed_unit_box",
        "correction":None,"folds":[{"control":to_dict(c),"treated":to_dict(t),
            "control_scale":str(control_scale),"treated_scale":str(treated_scale),
            "control_offset":"3","treated_offset":"5"}]})


def test_scale_sensitive_pruning_and_original_outcome_offset():
    pruned=program().prune()
    assert pruned.nodes_after == 2 and pruned.verify()["deletions"] == 1
    np.testing.assert_array_equal(pruned.predict(np.linspace(0,1,17)[:,None]),np.full(17,2.5))
    unequal=program(1,2).prune()
    assert unequal.nodes_after == unequal.nodes_before
    with pytest.raises(ValueError,match="covariates"):
        pruned.predict([[1.1]])


def test_tampered_sensitivity_rejected_even_with_valid_program_hashes():
    p=program().prune(); proof=p.certificate
    proof["folds"][0]["deletions"][0]["control_sensitivity"]="0"
    with pytest.raises(ValueError,match="sensitivity"):
        CertifiedContrast(p.original,p.retained,proof)


@pytest.mark.parametrize("field", ["control_scale", "treated_offset"])
def test_tampered_wrapper_rejected_even_if_hash_updated(field):
    p=program().prune(); payload=p.retained.to_dict(); proof=p.certificate
    payload["folds"][0][field]="7"
    proof["retained_sha256"]=_digest(payload)
    with pytest.raises(ValueError,match="wrapper"):
        CertifiedContrast(p.original,ContrastProgram(payload),proof)


def test_tampered_retained_graph_requires_replay_not_just_hash():
    p=program().prune(); payload=p.retained.to_dict(); proof=p.certificate
    payload["folds"][0]["control"]=to_dict(const(F(1,3)))
    proof["retained_sha256"]=_digest(payload)
    with pytest.raises(ValueError,match="replay"):
        CertifiedContrast(p.original,ContrastProgram(payload),proof)


def test_payload_copy_prevents_accidental_certificate_mutation():
    p=program().prune(); record=p.certificate
    record["bound"]="100"
    assert p.error_bound == 0 and p.verify()["verified"]
