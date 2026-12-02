# Validation of the extraction

The installed wheel passed **85 tests** and both examples from a temporary
working directory outside the repository. An import hook rejected any attempt
to import the original project. Tests exercise forward/gradient/compilation
agreement, constraint cache behavior, weighted symbolic scoring, exact rational
rewrites and pruning, certificate replay and tampering, preprocessing, input
validation, and S/T/ensemble prediction and JSON round trips.

Matched small fits were compared with the original array and cross-fit runners:
Logic-S, Logic-T, corrected Logic-S CF3, and corrected Logic-T CF3 returned
bitwise-identical potential outcomes. Both cross-fit comparisons also matched
selected symbolic terms and acceptance decisions. These checks used seed 42,
a generated 200-row, four-feature design, four clauses, k=2, three training
epochs, one restart, and a two-term/two-fold symbolic search. They establish
adapter agreement on those inputs; they are not new predictive-performance
results or a full benchmark rerun.

The ten extracted modules were checked for identical source or identical
selected numerical AST bodies. `SOURCE_PROVENANCE.json` records extraction
boundaries and hashes. A wheel built from the source distribution passed
`twine check`; the installed wheel supplied the code used in the external test.
`VALIDATION.json` records versions and the scope of the checks. Broader supported
Python/PyTorch/platform combinations remain to be tested before a stable release.
