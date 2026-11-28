# vMAR.MLP native Python consumer

The `vmar-mlp-native` Python package (`import vmar_mlp`) consumes the
independent C23 `libvmar_mlp` library. It does **not** implement Euler/RK4,
neural gradients, control, or temporal window algorithms in Python.

This Python wrapper is a research-stage API for the published C23 contracts:

| Family | Python consumer |
| --- | --- |
| Dense configurable networks | `Network(native, widths, activations, seed)` |
| Multioutput prediction | `Network.predict` |
| Parameters and analytic gradient | `.parameters`, `.loss_gradient` |
| Euler/RK4 supervised learning | `.step` |
| M0/M1/M2/M3 memory/control | `.dynamic_step` |
| Bounded training and observable trace | `.train` |
| State–action values, masks, argmax | `.evaluate_actions` |
| Multichannel temporal windows | `temporal_windows` |

The Python adapter accesses the existing C23 symbols directly through
`ctypes`. A native library must be available for the same architecture as
the Python process. Build it from the **sibling** vMAR.MLP C23 repository:

```sh
cmake -S . -B build-python -DVMAR_MLP_BUILD_SHARED=ON
cmake --build build-python --target vmar_mlp_shared
python3 -m pip install ./python
export VMAR_MLP_LIBRARY="$(pwd)/build-python/libvmar_mlp.dylib"  # macOS
python3 python/examples/complete_consumer.py
python3 -m unittest discover -s python/tests -v
```

On Linux use `libvmar_mlp.so`. For multi-configuration generators, locate
the actual shared library below `build-python` and set its absolute path.

The native library is built with vMAR as a **sibling** directory; the C23
core remains a separate maintained dependency. Running `pip install` alone
does not build or download that C23 dependency. This avoids redundant core
math and guarantees that consumers choose the exact binary they use.

Use `Network` in a `with` block or call `.close()` to release native memory.
Actions are **zero-based** in C23 and Python; R APIs use one-based indices.
These wrappers are not certified for shared mutation across threads.

Google Colab must first receive the matching vMAR and vMAR.MLP source
folders under `/content` and build the C23 library there; see
`../docs/INSTALLATION_EN.md` for cell-by-cell instructions.
