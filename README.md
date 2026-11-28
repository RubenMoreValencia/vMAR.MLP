# vMAR.MLP — Differential neural networks in C23

**GitHub distribution review:** C23 library, authentic researcher-supplied
R package (`R-package/`) and independent native Python consumer (`python/`)
in one source tree. C23 depends on the separately maintained sibling `vMAR`.

**Start:** [CLion/RStudio/Python/Colab installation](docs/INSTALLATION_EN.md) ·
[Instalación en español](docs/INSTALACION_ES.md) ·
[C23–R–Python public API](docs/PUBLIC_API_MATRIX.md) ·
[Publication review](docs/PUBLICATION_REVIEW.md).

The final [source comparison and metadata gate (Spanish)](docs/FINAL_RELEASE_REVIEW_ES.md)
confirms that the eight original C23 implementation/header files match the
available 2026-11-23 source snapshot. The authoritative latest local CLion
directory still requires direct comparison before uploading to GitHub.

**Version boundaries:** C23 `0.1.2`, authentic R package `0.1.3`, experimental
Python adapter `0.1.2a1`. Do not replace a newer local CLion source without
comparing changes.

**Researcher and author:** Rubén Alexander More Valencia  
**Project:** DSNeuralRNAS — Dynamics of Systems, Neural Regressors and Simple Architectures.  
**Scope:** C23 neural core, mathematically dependent on the independent `vMAR` C23 project; R reference package `vMAR.MLP` is maintained separately.

> **Source provenance / release qualification:** The C23 sources originate
> from the supplied project snapshot; the **original** later R package was
> separately supplied and is now included under `R-package/`. Compare this
> C23 source against the authoritative current CLion tree before publishing.

## Mathematical model

For configurable fully connected layers \(h_\ell=\phi_\ell(W_\ell h_{\ell-1}+b_\ell)\), define the mean-squared loss \(L(\theta)\). Differential parameter learning follows

\[
\frac{d\theta}{dt}=-\eta\nabla_\theta L(\theta).
\]

The C23 library evaluates prediction, analytic gradients, differential Euler/RK4 updates, optional memory/feedback dynamics and training trajectories by calling the **existing `vMAR` core**. It does not reimplement its integrators. G1.1-R extends the model with action evaluation and temporal window assembly, while maintaining the distinction between phenomenon time, optimization time and neural memory.

## Public API inventory

| Header | Purpose |
| --- | --- |
| `include/vmar_mlp/mlp.h` | configurable layers/activations, parameters, predictions, gradients and Euler/RK4 updates |
| `include/vmar_mlp/dynamics.h` | neural memory/control configuration |
| `include/vmar_mlp/training.h` | bounded training and observable training trace |
| `include/vmar_mlp/recovery.h` | action/value evaluation and multichannel temporal windows |

Every public C function declares its memory ownership, dimensional contract and status conventions in the corresponding header.

## Source layout

- `include/`, `src/`: public C23 interfaces and source.
- `tests/`: contract tests, optional independent R–C23 parity tests.
- `reference/`: scripts for generating the scientific oracles in RStudio.
- `examples/external_consumer/`: independent C23 consumer with `find_package`.
- `docs/`: dependency and interoperability guidance.

## Build in CLion / terminal on macOS

Clone `vMAR` and `vMAR.MLP` **side by side**:

```text
vMAR_Proyecto/
  vMAR/
  vMAR.MLP/
```

From the `vMAR.MLP` directory:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

The optional R-produced parity fixtures are loaded only if their CSV files exist. A missing optional fixture must not be reported as a passed numerical correspondence check. Configure an independent installation prefix for `vMAR` and `vMAR.MLP` before using their CMake package exports.

## Independent C23 consumer

After installing `vMAR` and `vMAR.MLP` to an appropriate shared prefix, the example uses the installed CMake target:

```sh
cmake -S examples/external_consumer -B build-consumer \
  -DCMAKE_PREFIX_PATH="/absolute/path/to/vmar-install"
cmake --build build-consumer
./build-consumer/vmar_mlp_consumer
```

## R and Python interoperability

- **R:** `R-package/` includes the investigator's source package 0.1.3; install `vMAR.Core` separately, then document/test/check it in RStudio. C23 and R are independent numerical implementations verified using independent R-generated fixtures.
- **Python:** `python/` contains a standalone native shared-library adapter for the four public C23 MLP families; see the [Python README](python/README.md). `vMAR.MLP.RL` remains a separate downstream RL distribution.

## Scientific interpretation

Matching numerical trajectories across implementations validates correspondence for the checked cases, not universal performance, superior generalization or the utility of neuronal memory/feedback. The G1.1-R decision and temporal evaluations are representative, not exhaustive.

**License and attribution:** MIT, © 2026 Rubén Alexander More Valencia. Please cite `CITATION.cff`. For the experimental RL extension and five reproducible dynamic scenarios, see `vMAR.MLP.RL`.
