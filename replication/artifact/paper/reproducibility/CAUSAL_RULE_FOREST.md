# Causal Rule Forest + causal tree: reconstruction protocol

This is a documented reconstruction of Hsu, Wu, and Kang (2024),
*Causal Rule Forest: Toward Interpretable and Precise Treatment Effect
Estimation*, https://arxiv.org/abs/2408.15055. It is **not author code**.
The paper and the first author's public repositories provided no implementation
link when inspected on 2026-09-20. Tables must label it
**CRF + CT (reimplementation)**. Differences from the published performance
cannot establish a failure to reproduce without resolving its unspecified settings.

## Method and implementation choices

The paper describes stacked forests that encode each observation by categorical
leaf membership, followed by an interpretable estimator. Its reported CRF + CT
uses a final causal tree. This implementation preserves that pipeline; it does
not substitute forest averaging or regression on a doubly robust target.

Reported IHDP settings retained: 200 forest trees, one randomly selected
covariate per tree, within-arm minimum size 1, bucket splitting enabled.
Leaf identifiers are categorical factors, permitting unions of regions as in
the paper's Section IV.B. Arbitrary integer order is never used for splitting.

The paper does not fully specify the following. We fix them before benchmark
scoring, without tuning against test effects:

- One forest representation layer, followed by one final causal tree. The
  algorithm permits multiple forest layers but does not report a chosen depth.
- Each tree samples floor(n_development/10) rows without replacement,
  matching the default sample budget in the original `causalForest` backend.
  We require at least four observations per arm in this sample and redraw
  otherwise. Half of each arm is used for growth; the remainder estimates
  leaf effects. Stratification avoids empty-arm honest samples.
- `split.Rule="CT"`, honest splitting and CV, alpha=0.5, bucketNum=5,
  bucketMax=100. Tree control defaults are made explicit: minsplit=20,
  minbucket=7, maxdepth=30, maxsurrogate=5, usesurrogate=2, initial cp=0.
  `minsize` counts the per-arm requirement and is distinct from minbucket.
- The final tree uses all development rows, divided into stratified growth
  and estimation halves, per-arm minsize=2, and 10-fold causal-tree CV on
  the growth half. Choose the smallest tree attaining minimum reported CV
  error, then estimate effects using the estimation half. The upstream
  representation used all development outcomes: this is tree-local honesty,
  **not** an assertion of independence across the entire representation pipeline.
- A rule category not observed in final-tree growth is routed as missing
  using the backend's surrogate/majority rules. Empty-arm estimation leaves
  inherit the parent estimate, as implemented by the causal-tree backend.
- The outcome scale is not standardized for fitting. No propensity or outcome
  nuisance regressions and no DR targets are supplied.
- If all learned rule features are constant, the final tree is a root whose
  effect is the estimation-half arm-mean difference. A constant numeric input
  prevents `na.causalTree` from dropping a predictor-free model frame. This
  edge case was found during the first implementation run; version 2 reruns
  every case with the fix. Version 1 and its sources remain archived and are
  not used for reporting. No configuration was changed based on accuracy.

The R backend is `htetree` 0.1.23, a maintained distribution of the
Athey/Imbens causal-tree implementation. References:
https://github.com/susanathey/causalTree and
https://cran.r-project.org/package=htetree.
The local reference environment is R 4.6.1. The R wrapper is original code;
dependencies are installed separately under their own licenses.

## Matched evaluation

Fixed cohorts: all 1,000 IHDP simulations; the same 135 selected ACIC-2018
variants (and existing 61-variant heterogeneous subset for reporting); all
80 Nie-Wager cases (20 seeds per setup). The authors' 100-case, 90/10 IHDP
experiment is not the same evaluation population as this paper.

All methods retain the archived treatment-stratified test indices. CRF pools
the four development partitions, totaling about 90%, as the external causal
forest and standalone SR baselines do. Preprocessing is still fitted only
on the original 50% training portion, consistent with archived baselines.
Normalization is checked against each reference record: sample outcome SD
on original training rows for IHDP/ACIC, population SD for Nie-Wager.
Test covariates are sent to R; test outcomes and counterfactual truth are not.

The runner checks exact test-index and truth equality with archived predictions.
Each result saves predictions, the full fitted R model including sampled row
indices, counts of rule/tree nodes, SHA256 hashes, and a completion record.
Failures remain explicit and cannot silently alter the evaluation cohort.
Timing is diagnostic and is not a cross-language speed comparison.

## Usage

Install R and these packages (a repo-local installation also works):

```r
install.packages(c("htetree", "jsonlite", "data.table"))
```

From the repository root, using Python with the benchmark dependencies:

```powershell
$env:LC_ALL = 'C'
$env:CRF_R_LIBRARY = (Resolve-Path tmp/crf_runtime/library).Path
& tmp/crf_runtime/R/bin/Rscript.exe --vanilla paper/reproducibility/test_causal_rule_forest.R
py paper/reproducibility/submission_crf.py init
py paper/reproducibility/submission_crf.py run --dataset ihdp --limit 3 --workers 3
py paper/reproducibility/submission_crf.py run --workers 4
py paper/reproducibility/submission_crf.py status
py paper/reproducibility/submission_crf_summary.py
```

Supply `--rscript /path/to/Rscript` (or set RSCRIPT) for another R installation.
Set CRF_R_LIBRARY for a custom package library. The experiment protocol freezes
source hashes; changing the fitting implementation requires a new output version.

`test_causal_rule_forest.R` verifies treatment-effect sign/recovery on a
planted heterogeneous signal, disjoint honest partitions, leaf routing against
the backend predictions, categorical-label renaming invariance, and saved-model
prediction equivalence. Benchmark smoke cases are for implementation validation,
not configuration selection. Full results should be reported only after matching
the prescribed cohort, with this reconstruction caveat retained.

Run `submission_crf_summary.py` after the existing manuscript table generators.
It verifies all 1,215 predictions/models, adds explicitly labeled comparative
rows, and writes the reconstruction-specific absolute and paired appendix
tables. The complete experiment is in `results/crf-ct-reconstruction-v2/`.
