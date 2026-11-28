# vMAR.MLP distribution publication review

## What was incorporated

- Kept the existing vMAR-dependent C23 source, headers, tests and CMake
  package (`vmar::mlp`).
- Added an opt-in `libvmar_mlp` **shared** target from the same C23 MLP
  sources for language-neutral consumers. C23 `vMAR` is linked as a
  mathematical dependency, not independently reproduced.
- Recovered the investigator-provided `vMAR.MLP` R package version 0.1.3,
  with roxygen-generated help, testthat tests, and R source, as `R-package`.
- Added independent Python ctypes access to **all four public C23 MLP
  functional families**: MLP, dynamics, training, recovery.
- Provided complete C23/R/Python/Colab installation instructions, both
  Spanish and English, and traceable public API inventory.

## Validation status

- The native C23 shared library was built with the baseline vMAR C23
  sources and the original four MLP C23 translation units using GCC on
  Linux; **5/5** new Python native smoke tests passed (including all four
  modes M0–M3). The wheel installed separately and these 5 tests passed
  against that installation.
- Four original C23 test executables (`test_mlp`, `test_dynamics`,
  `test_training`, `test_recovery`) were built manually against the same
  shared library and passed; the first two reported 88 and 154 assertions
  with zero failures, respectively.
- Independent CMake/CTest was **not rerun in this preparation environment**;
  the previously reported researcher results remain historical evidence:
  G1.1-R recovery 68 coordinates, zero failures, and historical C23
  MLP suites passed when the independent R fixture was supplied.
- Previously researcher-reported R package version 0.1.3 passed
  `devtools::check()` with 0 errors, 0 warnings, 0 notes. It should be
  repeated on the exact source folder selected for release.
- This work does not certify all Python/R/C23 parameters under every mode,
  nor validate scientific generalization. The stronger R–C23 independent
  oracle gates must be run on final source revisions.

## Publication blockers / maintainer checklist

- [ ] Confirm `vMAR` official GitHub revision has the required C23 public API.
- [ ] Compare this C23 0.1.2 tree against the investigator's latest CLion
      source before replacing any newer changes.
- [ ] Update the placeholder maintainer email in `R-package/DESCRIPTION`.
- [ ] Decide/version the C23, R and Python release tags consistently.
- [ ] Verify shared C23 build, installed CMake consumer, CTest and R CMD check
      on the exact final source in macOS.
- [ ] Produce final independent R–C23 parity fixtures and record checksums.
- [ ] Confirm licensing, CITATION, attribution and GitHub visibility.
- [ ] Publish only after owner approval.

**Negative outcomes must remain visible.** Earlier RL experiments found
no improvement in the reservoir and worse rewards in the factory system.
Neither a successful shared-library build nor any parity test proves a
universal advantage from memory, feedback or reinforcement learning.
