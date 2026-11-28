# Version history

## Unreleased — C23, R and Python interoperability distribution candidate

- Bundled investigator-supplied R package `vMAR.MLP` 0.1.3 with original
  R source, roxygen2 help, testthat and DESCRIPTION.
- Added optional C23 shared-library target built from the existing MLP
  translation units and linked to the separately maintained vMAR core.
- Added Python `vmar-mlp-native` 0.1.2a1 consumer for MLP, dynamics,
  training and G1.1-R recovery contracts, plus numerical smoke tests.
- Added CLion, RStudio, Python and Colab instructions and documented
  version differences and publication blockers.


## 0.1.2 — Historical C23 source candidate (publication assembly)

- Configurable fully connected neural networks, gradient and differential step.
- Memory, feedback and observable training traces via vMAR.
- G1.1-R recovery: action/value evaluation and multichannel temporal windows.
- Independent C23 tests and optional R-generated parity fixtures.
- Added bilingual GitHub documentation and an external C23 consumer example.

**Source caution:** The included CMake project declares `0.1.2`;
the investigator has since reported additional current source validations and
R package `0.1.3`. Verify this snapshot against the most recent CLion source
before assigning a publication tag.
