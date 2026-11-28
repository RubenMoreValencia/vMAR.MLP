#ifndef VMAR_MLP_DYNAMICS_H
#define VMAR_MLP_DYNAMICS_H

#include "vmar_mlp/mlp.h"
#include "vmar/control.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The documented mode numbers mirror vMAR's existing mechanism hierarchy.
 * M0: gradient flow, memory unchanged.
 * M1: memory observes gradient, no feedback to theta.
 * M2: fixed coupling, experimental; no guaranteed loss decrease.
 * M3: coupled feedback with loss-based backtracking, experimental.
 */
typedef enum vmar_mlp_mode {
    VMAR_MLP_M0 = 1,
    VMAR_MLP_M1 = 2,
    VMAR_MLP_M2 = 3,
    VMAR_MLP_M3 = 4
} vmar_mlp_mode;

typedef struct vmar_mlp_dynamics {
    vmar_mlp_mode mode;
    double eta, tau, coupling;
    vmar_control_policy control; /* used by M3; initial_step set to step */
} vmar_mlp_dynamics;

typedef struct vmar_mlp_observation {
    int accepted;
    size_t attempts, rejected, field_evaluations;
    double time_before, time_after, requested_step, effective_step;
    double loss_before, loss_after;
    double gradient_norm_before, memory_norm_before;
    double coupling_term_norm_before;
} vmar_mlp_observation;

/* `memory` has vmar_mlp_parameter_count(model) doubles and is caller-owned.
 * Even M0 accepts memory, but does not change it. The active model carries
 * theta. Confirmed steps update theta, memory, time and step_id together;
 * rejected proposals preserve them. This is a single-threaded API.
 */
vmar_status vmar_mlp_dynamic_step(
    vmar_mlp_model *model, const double *x, const double *target,
    size_t samples, vmar_integrator method, const vmar_mlp_dynamics *dynamics,
    double step, double *memory, size_t memory_size,
    double *time, size_t *step_id, vmar_mlp_observation *observation);

#ifdef __cplusplus
}
#endif
#endif
