# Replication: sparse Logic treatment-effect models and certified contrasts

This folder contains the implementation, fixed experiment settings, selected
prediction archives, and exact certificate evidence used by the paper. The four
ACIC feature-screen repairs are included and replace the older 24-feature fits.
All 135 ACIC cases now use a uniform configuration within each reported Logic
variant. Replacement was unconditional on the new errors.

The additional CRF + CT (reimplementation) baseline includes all 1,215 saved
fits and predictions. Its source audit and declared reconstruction choices are
in `artifact/paper/reproducibility/CAUSAL_RULE_FOREST.md`. Replay checks its
metrics and inserts its comparative table rows; R is needed only for refitting
or inspecting the saved R models. The R fitting environment is R 4.6.1 with
`htetree` 0.1.23, `jsonlite`, and `data.table`. This is not the authors' CRF code.

## Install

Use Python 3.13 (the recorded environment is 3.13.13). From this folder:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.1
python -m pip install -r requirements.txt
python reproduce.py verify
```

For the recorded NVIDIA setup, install the `torch==2.12.1` CUDA 12.6 wheel
instead of a CPU wheel, using the PyTorch CUDA 12.6 package index. Hardware and
the recorded installed versions are in `environment.json`. The fitting commands
default to CPU; pass `--device cuda` explicitly for GPU fitting. External neural
comparators and the causal forest retain their recorded CPU configuration.
GPU/CPU and library changes can change fitted parameters; saved-evidence replay
is the route for checking the exact reported results.

Figures use Times New Roman when installed, with STIX as a portable serif
fallback. The supplied figure PDFs embed their fonts; compiling the paper
in Overleaf does not require installing those fonts.

## Check the reported evidence without refitting

```sh
python reproduce.py test
python reproduce.py replay
```

`replay` makes a separate `replay/` working copy. It recomputes all 10,000 IHDP
prediction errors, the matched synthetic comparison, restricted-SR comparisons,
the 60 rational deletion certificates (2,117 deletions), stroke OOF summaries,
and the model/stroke figures. It independently checks ACIC metrics and the stroke
rational graph. Every regenerated numeric LaTeX table must match the release.
Raw data are unnecessary for these checks. Some tables read supplied analyzed
summaries; full regeneration of those summaries requires the next command.

For raw-data split checks, effect-modifier recovery, factorization replay,
stroke cohort reconstruction and full figure/table analysis, obtain the exact
inputs described in [DATA.md](DATA.md), then run:

```sh
python reproduce.py stage-data --simulations /path/to/data --stroke-csv /path/to/edinburgh_IST_corrected.csv
python reproduce.py check-data
python reproduce.py replay --workspace replay-full --with-data
```

All paths after `--simulations` and `--stroke-csv` are user-supplied. The staging
command checks hashes before copying. No task relies on the author's absolute
directories. The `nrn_testing/data` and `yu_sun_data/workable_csv` directory names
inside this folder are compatibility paths for the unchanged research scripts.

## Refit from raw inputs

Fresh fits use the original fitting functions, splitters, and preprocessing,
with explicit protocols instead of discovering settings from old model fits.
They write to separate, resumable workspaces and cannot replace `artifact/`.

```sh
# Full panels: 10,000 IHDP, 1,276 ACIC, and 560 Nie-Wager fits.
python reproduce.py fit ihdp --workspace refit-ihdp --device cuda
python reproduce.py fit acic_2018 --workspace refit-acic --device cuda
python reproduce.py fit nie_wager --workspace refit-nw --device cuda

# A small execution check, not a reproduction of paper accuracy:
python reproduce.py fit nie_wager --workspace smoke --cases 1 --models s-cf3 --smoke
```

The Nie-Wager panel contains only S/T CF3 plus the four external comparators and
restricted SR; use `--models s-cf3` for its Logic smoke check. The IHDP/ACIC
aliases are `logic-s`, `additive`, `promoted`, `s-cf3`, `t-cf3`, `sr`, `forest`,
`tarnet`, `dragonnet`, and `tarreg`. `promoted` means inserted arm predicates
and refitting. The six-term treatment-structured SR control has constant
arm-mean initialization and no DR targets. ACIC SR runs on the fixed 61-case
heterogeneous subset; other ACIC methods run on all 135 cases.

Use `--cases N` for the deterministic first N cases. `--shards K --shard J`
partitions cases into disjoint workers (0 <= J < K). Initialize the workspace
with a single worker before starting additional shards. Each successful fit
writes predictions before atomically publishing its completed record;
configurations and source hashes are checked on resume. Single-worker runs
write `results/refit/summary.json`.
Crossfit fits export all fold programs; IHDP 001--030 also receive exact rational
certificates verified by the original deletion checker.

## Refit the stroke case study

```sh
python reproduce.py stroke --workspace refit-stroke --device cuda
```

This runs five outer folds, three inner residual folds, and matched SR/RF
comparators for seeds 42--44, followed by the seed-42 explanatory fit, its
certificate, and figures. Stages can be resumed explicitly with
`--stage outer|nested|baselines|final|report --seed 42` (or 43/44 where relevant).
Run outer before nested for each seed. Report requires all three seeds and the
final fit. The deployed explanatory model is the Logic-S base. The centered
correction is retained as a forced-candidate diagnostic; it failed the gate in
the reported final fit. Its presence in saved files does not make it deployed.
Fresh reports list the terms actually selected and draw the newly fitted
benefit distribution. The paper's fixed five-term illustration is regenerated
only by archived-evidence replay. Add `--smoke` for a ten-epoch, one-restart
execution check of the complete nested workflow.

## Appendix symbolic-search pilots

```sh
python reproduce.py pilot ihdp --workspace pilot-ihdp
python reproduce.py pilot acic_2018 --workspace pilot-acic
```

These rerun the 12-case IHDP and five-case 5,000-row/177-covariate ACIC pilots,
including restricted dictionary search and evolutionary GP. The ACIC pilot
uses top-48 screening and four terms. The main CF3/SR panels use their recorded
six-term settings. Run timing pilots alone on otherwise idle hardware; their
wall times are machine-specific. GP is genetic programming.

## Contents and provenance

- `artifact/src/`: transitive library dependencies, retained as intact modules.
- `artifact/paper/reproducibility/`: paper analyses and the helpers they import.
- `artifact/results/`: selected records, predictions, programs and certificates.
- `artifact/paper/tables/` and `figures/`: the paper's actual included outputs.
- `protocols.json`: fixed model settings, cases, and normalization conventions.
- `MANIFEST.json`: every release file's hash and inclusion reason.
- `relocation.json`: original/new hashes for path metadata and dependent hashes.
- `CLAIMS.md`: map from findings to commands, inputs and expected checks.
- `VALIDATION.json`: tests actually performed on this release.

Research Python files and prediction arrays retain their original bytes. Saved
JSON path metadata is made relative, and hashes of those changed JSON files are
propagated to their dependents. Numerical values are not changed. Old rejected
model fits, worker scripts, editor history and unrelated datasets are excluded;
some historical helper modules retain unused functions to avoid maintaining a
second implementation. The four superseded ACIC records remain only where
required by the replacement audit.

Exact certificates concern real-arithmetic exported graphs. Neural-export
agreement is a separate numerical check. Main-panel intervals condition on the
fixed benchmark cohort and fitting seed. Stroke score checks are exploratory,
not clinical validation of personalized treatment benefit.
