# Distribution API matrix and mathematical boundaries

| C23 contract | R vMAR.MLP 0.1.3 | Python vmar-mlp-native | Scientific status |
| --- | --- | --- | --- |
| `mlp.h`: architectures, prediction, parameters | `vmar_mlp_create`, `vmar_mlp_predict` | `Network`, `.predict`, `.parameters` | Native C23 smoke test |
| `mlp.h`: analytic loss and gradient | `vmar_mlp_loss_gradient` | `.loss_gradient` | Native smoke test |
| `mlp.h`: Euler/RK4 learning | `vmar_mlp_step` | `.step` | Native smoke test |
| `dynamics.h`: modes M0–M3, neuronal memory and control | R dynamics implementation | `.dynamic_step` | Native smoke test (M1) |
| `training.h`: bounded training, trajectory | `vmar_mlp_train` | `.train` | Native smoke test |
| `recovery.h`: action evaluation/mask | `vmar_mlp_evaluate_actions` | `.evaluate_actions` | Native smoke test |
| `recovery.h`: multichannel temporal windows | `vmar_mlp_temporal_windows` | `temporal_windows` | Native smoke test |

The C23 library itself declares version **0.1.2**; the authentic R source
package version is **0.1.3**; the experimental Python distribution version
is **0.1.2a1**. These separate versions are not a claim of identical API
coverage. The native Python checks use C23 symbols, while the historical
68-coordinate R–C23 recovery fixture and 2,465-coordinate neural learning
oracle are researcher-reported independent experiments and should be
regenerated for the exact final published sources.

Mathematical dimensions: `x` is sample-major; a model can have arbitrary
positive layer widths including multiple output units. The MLP supervises
the parameter-learning time `s`, which is distinct from a phenomenon's
time `t` and from neural memory `m`. Temporal windows belong to application
data preparation, and RL experience replay is not vMAR neural memory.

The model does not imply that M2/M3 coupling universally improves results.
RL policies and scenario-specific simulators remain consumers in the later
`vMAR.MLP.RL` distribution, not new numerical algorithms in vMAR.
