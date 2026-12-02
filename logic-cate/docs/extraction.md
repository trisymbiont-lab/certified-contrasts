# Extraction boundary

Preserved numerical core:

- Hard top-k learnable DNF block, logic gates and units, constrained trainer.
- Factual S kernel and the scalar-regression kernel used for each T arm.
- Formula DAG compilation, rewrites, traces, interval bounds, MILP encoding.
- Within-arm residual screening and restricted factual symbolic search.
- Fitted arm/ensemble decomposition and variable-role utilities.
- Exact rational normalization, sensitivity analysis and contrast pruning.

The hard top-k block is extracted from a module containing several unrelated
experimental architectures. Factual search is extracted without Robinson
searches. The S wrapper retains its fitting/prediction/compilation methods;
benchmark-report and paper-specific audit methods are excluded. The private
T scalar kernel's original name remains so its origin is easy to trace.

New adapters provide array-based constructors, explicit partitions, reusable
configuration objects, covariate transforms, ordinary outcome/effect prediction,
cross-fit assembly, correction acceptance, and self-contained certificate JSON.
They use no repository path manipulation or imports from the original project.

No datasets, saved fits, paper tables/figures, benchmark catalog, experiment CLI,
causal-discovery machinery, nuisance learners, or third-party baselines are
included. There is no `gplearn` genetic-programming dependency: the extracted
symbolic search is the restricted treatment-structured method.

`SOURCE_PROVENANCE.json` records the original file hashes, selected definitions,
and extraction scope. Original files and historical archives remain unchanged.
The repository's replication folder serves the separate paper-replay purpose.

The public API is a research preview. Core code is private under `_core` so
callers can rely on short public imports while implementation names evolve.
The package deliberately does not add a sklearn inheritance contract, training
checkpoint format, distributed runner, tuning service, or dataset loader.

