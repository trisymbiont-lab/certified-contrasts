# Finding-to-command map

Commands below run from this folder through `reproduce.py`. Research scripts
are inside `artifact/paper/reproducibility/`; `replay` runs them in a separate
copy, never overwriting the release.

1. **Predictive adequacy, paired errors and SR comparisons.**
   `replay` runs `summarize_ihdp1000.py`, `submission_nw.py`,
   `submission_sr_summary.py`, and `submission_tables.py`.
   IHDP: 1,000 cases/10 models; ACIC: 135 cases/9 models plus SR on 61 cases;
   Nie-Wager: four setups, 20 generated datasets each, seven models.
   `replay --with-data` also regenerates `submission_evidence.py` from the
   predictions and exact raw response surfaces. `fit` reproduces the fitting
   functions and writes fresh per-case and paired summaries.

2. **Base/correction division of labor and effect-modifier recovery.**
   `replay --with-data`: `submission_evidence.py`. The correction ablation
   uses each model's own saved base prediction, never a separately trained
   model. IHDP modifier truth is reconstructed from its noiseless response
   surfaces. Normalization uses training outcome SD, not test SD.

3. **Parameter, graph, rewrite and contrast-pruning reductions.**
   `replay`: `submission_certification.py`, `verify_rational_certificates.py`,
   `render_certification_table.py`, and `submission_pruning_ablation.py`.
   The renderer also checks the archived TARNet/DragonNet parameter counts.
   Expected: 30 paired S/T CF3 cases,
   60 exact certificates, 2,117 independently replayed deletions. All accepted
   symbolic corrections, offsets, scales and 1/3 fold weights are retained.
   `fit ihdp` exports fresh CF3 programs and certifies cases 001--030.

4. **Complete support and prognostic/effect/null decomposition.**
   `replay --with-data`: `submission_full_support.py` and
   `submission_factorization.py`. The raw inputs are needed for truth-support
   recovery and numerical arm-level reconstruction checks.

5. **Worked example and model construction.**
   `replay`: `make_model_figures.py`, `extracted_dag_figure.py`, and
   `check_dnf_specification.py`. The extracted DAG figure replays all 52
   deletions for IHDP 005, then draws the actual 111-node and 20-node
   first-fold graphs. Its JSON records every node and edge and the exact
   coefficients. No raw data or fitting is needed for this figure;
   `replay --with-data` also runs `worked_crossfit_contrast.py --render-only`
   because its slice is anchored at the raw training medians. The worked example
   is IHDP 005; its compactness is not the cohort estimate. DNF checks compare
   the written formulas, neural forward pass and compiled program, including
   top-K masks, treatment polarity and STE gradients.

6. **Stroke case study.**
   `replay`: `sandercock_oof_multiseed_summary.py`, `final_paper_figures.py`,
   `sandercock_formula_table.py`, and an independent rational graph replay in
   `validate_bundle.py`. `replay --with-data` additionally reconstructs the
   cohort, final fit preprocessing, role probes and neural/export agreement.
   `stroke` refits the nested evaluation and the final explanatory object.
   Expected release: 5,978 patients; seeds 42--44; 744 base parameters; final
   base graph 76 compiled nodes and 58 after rewriting; no further exact
   contrast deletion. The forced five-term correction failed its gate and is
   not deployed.

7. **Partition parity.**
   `replay --with-data`: `benchmark_split_audit.py`. Reconstructs the benchmark
   split indices and stroke folds and compares them with saved arrays. The
   main benchmark has a 10% test partition. The stroke evaluation uses its
   explicitly different nested outer-fold protocol.

8. **Appendix restricted/evolutionary symbolic-search pilot.**
   `replay --with-data`: `summarize_restricted_sr_trial.py` and
   `summarize_acic_sr_trial.py`. `pilot` refits the 12 IHDP and five ACIC cases.
   Reported wall times are diagnostic for the recorded hardware, not promises
   for another machine. The historical ACIC ledger retains four unfinished
   sixth-case entries; the fixed five-case analysis excludes them.

## Known reproducibility limits

- The IHDP-1000 archive contains the authorized mixture of execution devices
  and pre/post optimization implementations. Fresh fitting uses the current
  implementation and declared device. It reproduces the method and fixed
  experiment design, not a promise of bitwise retraining equivalence.
- The synthetic Logic CF3 runner retained per-case metrics but not prediction
  arrays. Their archived metrics can be recomputed by refitting; source-level
  generator/split checks do not substitute for absent predictions.
- Replaying exact certificates proves statements about the serialized
  real-arithmetic graph, separately from floating-point neural evaluation.
- All tables derived from supplied summaries are identified above. Use the
  full-data route to reconstruct those summaries from raw inputs.
