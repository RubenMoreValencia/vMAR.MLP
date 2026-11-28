# Consumer and numerical documentation

## C23 API ownership

- Model pointers returned by `vmar_mlp_create` are owned by the caller;
  release with `vmar_mlp_free`.
- `vmar_mlp_parameters` returns mutable model-owned parameter storage;
  its length is `vmar_mlp_parameter_count`.
- Predictions must allocate `vmar_mlp_output_width` doubles. Inputs must
  contain `vmar_mlp_input_width` doubles.
- `vmar_mlp_loss_gradient` returns a sample/output-averaged MSE and a
  parameter-count-sized analytical gradient without training.
- `vmar_mlp_step` integrates gradient flow through the established `vMAR`
  C23 integrator, with explicit optimizer time and step size.
- Recovery functions use the exact dimensions in `recovery.h`; action
  indices are **zero-based** in C23.

## Dependency and reproducibility

Compile with a C23 compiler. This historical snapshot expects sibling
`../vMAR`; the `vmar::mlp` target uses `vmar::core` and should not embed or
replace core source code. `reference/` contains R-side fixture generators
for selected parity contracts; configure again after generating fixtures.

## RStudio

Use the separately maintained `vMAR.MLP` R package as the mathematical
reference. Run `devtools::document()`, `devtools::test()` and
`devtools::check()` from its own R package root. Source code for that R
package is **not included here** because the current RStudio project files
were not supplied in this publication assembly. No R check is claimed for
the C23-only folder.

## Python

For a working C23-backed Python consumer of configurable MLP operations
and RL, install `vmar-mlp-rl` from the sibling `vMAR.MLP.RL/python/`
project after building the shared C23 library. Use the Python example there.
An independent standalone Python package for the *entire* vMAR.MLP C23 API
(including neural memory/controller configuration) is not yet included.
