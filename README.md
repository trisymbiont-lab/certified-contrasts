# Certified contrast explanations

Code and evidence for the working paper **"Certified Contrast Explanations for Neuro-Symbolic Treatment-Effect Models"** (Kevin O'Connor, Trisymbiont Research Group, UCLA).

Research notes summarizing the method and results: <https://trisymbiont-lab.github.io/notes/certified-contrasts.html>

The models are sparse logic circuits built from modified Łukasiewicz gates, plus a compact symbolic refinement searched from held-out residuals. A contrast-aware pruning certificate deletes structure shared by the treated and control arms. It proves, exactly and over a declared input box, that the fitted treatment effect does not change.

## What's here

| Folder | What it is |
|---|---|
| [`logic-cate/`](logic-cate/) | A standalone package for fitting these models on your own data. It depends only on NumPy, scikit-learn and PyTorch. Start here if you want to use the method. |
| [`replication/`](replication/) | Everything needed to check or rerun the paper: the fixed protocols, the research code, tests, and a single `reproduce.py` entry point. |

## Use the method

```sh
cd logic-cate
python -m pip install .
python examples/quickstart.py
```

See [`logic-cate/README.md`](logic-cate/README.md) for the API.

## Check the paper's numbers

The saved evidence (predictions, fitted programs and certificates, about 1.1 GB) is too large for git. It is attached to the [v1 release](https://github.com/trisymbiont-lab/certified-contrasts/releases/tag/v1) as `evidence-results.zip`. Download it and unzip it into `replication/artifact/`, so that `replication/artifact/results/` exists. Then:

```sh
cd replication
python reproduce.py verify   # checks every release file against MANIFEST.json
python reproduce.py test
python reproduce.py replay   # recomputes the reported tables and all 60 certificates
```

`replay` needs no raw data. To refit from scratch, or to rebuild the summaries that need raw inputs, get the IHDP, ACIC 2018 and International Stroke Trial data as described in [`replication/DATA.md`](replication/DATA.md). No third-party data is redistributed here. [`replication/README.md`](replication/README.md) covers installation and every command. [`replication/CLAIMS.md`](replication/CLAIMS.md) maps each finding to the command that checks it.

## License

MIT. See [LICENSE](LICENSE).
