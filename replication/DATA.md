# Exact benchmark inputs

`data_manifest.json` lists the precise relative filenames, sizes and SHA-256
checksums. The loader never silently substitutes a different simulation release.
Raw input files are not part of the code release; stage the matching inputs
using `reproduce.py stage-data`. No private author directory is needed.

## IHDP

Supply all 1,000 per-simulation CSVs, `ihdp_sim_001.csv` through
`ihdp_sim_1000.csv`, under a supplied `ihdp_sims/` directory. Each has 747 rows
and columns `treatment,y_factual,y_cfactual,mu0,mu1,x1,...,x25`, in that order.
The loader preserves row and column order. CATE truth is `mu1-mu0`; observed
outcomes are `y_factual`. The archived benchmark uses these CSV exports, not
the original train/test split of a downloaded NPZ release.

The [CFRNet authors' repository](https://github.com/clinicalml/cfrnet) describes
the IHDP benchmark, and [NPCI](https://github.com/vdorie/npci) records the
response-surface construction. Obtain the exact per-simulation CSV exports
from the authors of this paper if your download has a different serialization
or row order. A generic IHDP release is not enough to assert byte identity.
The supplied predictions and test indices permit exact result replay without
obtaining the raw files.

## ACIC 2018

Use the [official ACIC 2018 challenge collection](https://www.synapse.org/Synapse:syn11294478/datasets/).
For each listed simulation identifier, supply `<id>.csv` and `<id>_cf.csv`,
plus the common `x.csv`, under `acic_2018/`. The observed file needs
`sample_id,z,y`, the counterfactual file `sample_id,y0,y1`, and `x.csv` contains
`sample_id` and all 177 covariates. Files are joined one-to-one by `sample_id`.
Rows with nonfinite required values are removed by the original loader before
splitting. No outcome-based case filtering occurs during acquisition.

The primary panel is the 135 IDs in
`artifact/benchmark_assets/selectors/acic_2018_represented_under_10000_135.txt`.
The main heterogeneous-effect comparison contains 61 of those IDs, as listed
in `protocols.json`. The five-case SR pilot is a separate fixed size-selected
cohort. The manifest contains the union of necessary input files.

## International Stroke Trial

Use the corrected **IST-1 version 2** release from
[Edinburgh DataShare, DOI 10.7488/ds/104](https://doi.org/10.7488/ds/104),
not IST-3 or the superseded erroneous export. The supplied filename is
`edinburgh_IST_corrected.csv`; preserve the CSV values and order. The code reads
Latin-1. The source publication's
[correction notice](https://pmc.ncbi.nlm.nih.gov/articles/PMC3320519/)
explains the corrected release.

The unchanged loader in `artifact/src/causal_predicate_invention/benchmarks/datasets.py`
defines all cohort exclusions, feature encodings and missingness handling.
The retained cohort has 5,978 patients and 45 encoded covariates. Aspirin is the
treatment; the adverse outcome is six-month death/dependency. Recent heparin
and randomized heparin rows are excluded by the cohort definition.

## Locally stage and verify

```sh
python reproduce.py stage-data --simulations /path/containing/ihdp_sims/and/acic_2018 --stroke-csv /path/to/edinburgh_IST_corrected.csv
python reproduce.py check-data
```

Input redistribution remains subject to each source's terms. This folder does
not add a license to third-party data. The generated Nie-Wager experiments
require no downloaded dataset.
