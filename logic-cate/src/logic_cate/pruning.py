"""Portable circuit snapshots and replayable exact contrast certificates.

The proof domain is the entire preprocessed unit box. Float coefficients
are interpreted as their exact binary rationals. Numerical evaluation uses
float64 and is distinct from the exact rational proof.
"""
from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import numpy as np
from ._core import rational as q
from ._core.predicate_invention import SymbolicExpression, FactualSymbolicCorrectionSet
from ._validation import matrix
from .artifacts import write_json


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _specialize(root, index, value):
    memo = {}
    def visit(node):
        if node not in memo:
            memo[node] = (q.const(value) if node.kind == "VAR" and node.index == index else
                          q.Q(node.kind, tuple(visit(c) for c in node.kids), node.value, node.index))
        return memo[node]
    return q.norm(visit(root))


def _correction(record):
    if record is None:
        return None
    return FactualSymbolicCorrectionSet(
        expressions=tuple(SymbolicExpression(**{**e, "features": tuple(e["features"])})
                          for e in record["expressions"]),
        control_intercept=record["control_intercept"],
        treatment_intercept=record["treatment_intercept"],
        control_coefficients=tuple(record["control_coefficients"]),
        treatment_coefficients=tuple(record["treatment_coefficients"]))


class ContrastProgram:
    """Snapshot of the complete fitted contrast, including active correction.

    Input is raw X when the estimator used preprocessing; otherwise X must
    already be in [0,1]. ``to_dict`` exposes the exact nodes and wrapper.
    """
    def __init__(self, payload):
        self._payload = deepcopy(payload)
        p = self._payload
        _require(p.get("schema") == "logic-cate-program-v1", "unknown program schema")
        self.n_features = p["n_features"]
        _require(isinstance(self.n_features, int) and self.n_features > 0, "invalid feature count")
        _require(len(p["feature_names"]) == self.n_features and
                 all(isinstance(v, str) for v in p["feature_names"]) and
                 len(set(p["feature_names"])) == self.n_features, "invalid feature names")
        _require(p["domain"] == "preprocessed_unit_box", "unsupported proof domain")
        _require(p["kind"] in ("s", "t"), "invalid model kind")
        tr = p["preprocessing"]
        if tr is not None:
            _require(tr["kind"] == "minmax_clip", "unsupported preprocessing")
            for name in ("scale", "offset"):
                v = np.asarray(tr[name], float)
                _require(v.shape == (self.n_features,) and np.isfinite(v).all(), "invalid preprocessing vector")
            _require(np.all(np.asarray(tr["scale"]) > 0), "preprocessing scales must be positive")
        _require(len(p["folds"]) > 0, "program needs at least one fold")
        self._roots = []
        for fold in p["folds"]:
            roots = tuple(q.from_dict(fold[a]) for a in ("control", "treated"))
            for root in roots:
                for n in q.nodes(root):
                    _require(n.kind in ("VAR", "CONST", "DIL", "NEG", "OSUM", "OPROD"), "unsupported rational operation")
                    if n.kind == "VAR":
                        _require(isinstance(n.index, int) and 0 <= n.index < self.n_features, "invalid variable index")
                    if n.kind in ("DIL", "CONST"):
                        _require(n.value is not None and 0 <= n.value <= 1, "logic coefficient outside [0,1]")
                    _require((n.kind not in ("VAR", "CONST") or len(n.kids) == 0) and
                             (n.kind not in ("NEG", "DIL") or len(n.kids) == 1) and
                             (n.kind not in ("OSUM", "OPROD") or len(n.kids) > 0), "invalid node arity")
            for a in ("control", "treated"):
                _require(F(fold[a+"_scale"]) > 0, "outcome scale must be positive")
                F(fold[a+"_offset"])
            self._roots.append(roots)
        self._correction = _correction(p["correction"])
        if self._correction is not None:
            c = self._correction
            _require(len(c.expressions) > 0 and len(c.expressions) == len(c.control_coefficients) == len(c.treatment_coefficients), "invalid correction dimensions")
            _require(np.isfinite([c.control_intercept, c.treatment_intercept, *c.control_coefficients, *c.treatment_coefficients]).all(), "invalid correction coefficient")
            for e in c.expressions:
                _require(all(isinstance(i, int) and 0 <= i < self.n_features for i in e.features), "invalid correction feature")
                _require(np.isfinite(e.scale), "invalid expression scale")
                e.evaluate(np.zeros((1, self.n_features)))

    def to_dict(self):
        return deepcopy(self._payload)

    @property
    def node_count(self):
        """Distinct base nodes per fold, summed; wrapper/correction excluded."""
        return sum(q.size(*roots) for roots in self._roots)

    def _transform(self, X):
        p = self._payload["preprocessing"]
        X = matrix(X, self.n_features, unit=p is None)
        if p is not None:
            X = np.clip(X*np.asarray(p["scale"])+np.asarray(p["offset"]), 0, 1)
        # Training kernels consume float32 covariates. Preserve that conversion
        # before evaluating the exported rational coefficients in float64.
        return X.astype(np.float32).astype(float)

    def _arms(self, X):
        from .estimators import PotentialOutcomes
        z = self._transform(X)
        arms = []
        for a, name in enumerate(("control", "treated")):
            values = [float(F(f[name+"_offset"])) + float(F(f[name+"_scale"]))*q.evaluate(r[a], z)
                      for f, r in zip(self._payload["folds"], self._roots)]
            value = np.mean(values, axis=0)
            if self._correction is not None:
                value = value + self._correction.predict_outcome(z, a)
            arms.append(value)
        return PotentialOutcomes(*arms)

    def predict_effect(self, X):
        return self._arms(X).effect

    predict = predict_effect

    def prune(self):
        """Certify zero-error branch deletions on the full unit input box."""
        retained = self.to_dict()
        steps = []
        try:
            for fold, roots in zip(retained["folds"], self._roots):
                result = q.prune(*roots, control_scale=F(fold["control_scale"]),
                                 treated_scale=F(fold["treated_scale"]), width=self.n_features)
                fold["control"], fold["treated"] = q.to_dict(result["control"]), q.to_dict(result["treated"])
                steps.append({"before": result["before"], "after": result["after"],
                              "deletions": result["deletions"], "bound": "0"})
            certificate = {"schema": "logic-cate-certificate-v1", "source_sha256": _digest(self._payload),
                           "retained_sha256": _digest(retained), "folds": steps, "bound": "0"}
            return CertifiedContrast(self, ContrastProgram(retained), certificate)
        finally:
            q.norm.cache_clear()

    def save(self, path):
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class CertifiedContrast:
    """Original and retained contrast programs plus replayable deletion proof.

    This object exposes effect prediction only: pruning can change both arm
    outputs while preserving their difference. It is not an outcome model.
    """
    def __init__(self, original, retained, certificate):
        self.original = original
        self.retained = retained
        self._certificate = deepcopy(certificate)
        self.verify()

    @property
    def certificate(self):
        return deepcopy(self._certificate)

    @property
    def nodes_before(self):
        return sum(f["before"] for f in self._certificate["folds"])

    @property
    def nodes_after(self):
        return sum(f["after"] for f in self._certificate["folds"])

    @property
    def error_bound(self):
        return F(self._certificate["bound"])

    def predict_effect(self, X):
        return self.retained.predict_effect(X)

    predict = predict_effect

    def verify(self):
        """Replay evidence from the original graph; reject altered proof/wrapper."""
        p, r = self.original.to_dict(), self.retained.to_dict()
        proof = self._certificate
        _require(proof.get("schema") == "logic-cate-certificate-v1", "unknown certificate schema")
        _require(_digest(p) == proof["source_sha256"] and _digest(r) == proof["retained_sha256"], "program digest mismatch")
        _require({k:v for k,v in p.items() if k != "folds"} == {k:v for k,v in r.items() if k != "folds"}, "preprocessing, domain, correction, or metadata changed")
        _require(len(p["folds"]) == len(r["folds"]) == len(proof["folds"]), "fold count changed")
        _require(F(proof["bound"]) == 0, "only exact zero-error certificates are supported")
        count = 0
        try:
            for source, kept, evidence in zip(p["folds"], r["folds"], proof["folds"]):
                _require({k:v for k,v in source.items() if k not in ("control", "treated")} ==
                         {k:v for k,v in kept.items() if k not in ("control", "treated")}, "outcome wrapper changed")
                c, t = (q.norm(q.from_dict(source[a])) for a in ("control", "treated"))
                _require(evidence["before"] == q.size(c,t), "wrong initial node count")
                for step in evidence["deletions"]:
                    branch = q.from_dict(step["branch"])
                    _require(branch.kind == "DIL" and branch in set(q.nodes(c)+q.nodes(t)), "deletion target is absent or invalid")
                    dc, dt = q.sensitivity(c, branch, self.original.n_features), q.sensitivity(t, branch, self.original.n_features)
                    _require(dc is not None and dt is not None, "deletion crosses an uncertified clamp")
                    _require(dc == F(step["control_sensitivity"]) and dt == F(step["treated_sensitivity"]), "incorrect sensitivity")
                    _require(F(source["control_scale"])*dc == F(source["treated_scale"])*dt, "scaled contrast is not preserved")
                    _require(F(step["raw_error"]) == 0, "nonzero deletion cost")
                    c, t = q.replace(c, branch), q.replace(t, branch)
                    count += 1
                _require(c == q.from_dict(kept["control"]) and t == q.from_dict(kept["treated"]), "retained program differs from replay")
                _require(evidence["after"] == q.size(c,t) and F(evidence["bound"]) == 0, "incorrect retained count or bound")
        finally:
            q.norm.cache_clear()
        return {"verified": True, "deletions": count, "error_bound": "0"}

    def to_dict(self):
        return {"schema": "logic-cate-certified-contrast-v1", "original": self.original.to_dict(),
                "retained": self.retained.to_dict(), "certificate": self.certificate}

    def save(self, path):
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        _require(record.get("schema") == "logic-cate-certified-contrast-v1", "unknown export schema")
        return cls(ContrastProgram(record["original"]), ContrastProgram(record["retained"]), record["certificate"])


def export_model(model, *, feature_names=None):
    width = model.n_features_in_
    names = list(feature_names) if feature_names is not None else [f"x{i+1}" for i in range(width)]
    folds = []
    for members in model.members_:
        if model.kind == "s":
            learner, = members
            root = q.from_dict(learner.compiled_formula(simplify=False).to_dict())
            roots = [_specialize(root, width, a) for a in (0, 1)]
            learners = [learner, learner]
        else:
            learners = members
            roots = [q.norm(q.from_dict(m.result_.block.compile()[0].to_dict())) for m in members]
        fold = {}
        for name, root, learner in zip(("control", "treated"), roots, learners):
            fold[name] = q.to_dict(root)
            fold[name+"_scale"] = str(F(learner.target_range_))
            fold[name+"_offset"] = str(F(learner.target_low_))
        folds.append(fold)
    scaler = model.scaler_
    preprocessing = None if scaler is None else {
        "kind": "minmax_clip", "scale": scaler.scale_.tolist(), "offset": scaler.min_.tolist()}
    payload = {"schema": "logic-cate-program-v1", "kind": model.kind,
               "n_features": width, "feature_names": names,
               "domain": "preprocessed_unit_box", "preprocessing": preprocessing,
               "folds": folds,
               "correction": None if model.correction_ is None else asdict(model.correction_)}
    q.norm.cache_clear()
    return ContrastProgram(payload)
