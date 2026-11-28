#ifndef VMAR_MLP_TRAINING_H
#define VMAR_MLP_TRAINING_H

#include "vmar_mlp/dynamics.h"

#ifdef __cplusplus
extern "C" {
#endif

/* High-level bounded training. The model owns theta; the result owns the
 * memory and trajectory. No external numerical library is required. */
typedef struct vmar_mlp_training_config {
    vmar_integrator integrator;
    vmar_mlp_dynamics dynamics;
    double initial_memory;
    double initial_time;
    double target_time;
    double nominal_step;
    size_t max_proposals;
} vmar_mlp_training_config;

typedef struct vmar_mlp_trace_point {
    size_t proposal_id;
    double time;
    double loss;
    double gradient_norm;
    double memory_norm;
    double coupling_norm;
    double effective_step;
    int accepted;
    size_t rejected;
    size_t field_evaluations;
} vmar_mlp_trace_point;

typedef enum vmar_mlp_run_status {
    VMAR_MLP_REACHED_TARGET = 1,
    VMAR_MLP_CONTROL_EXHAUSTED = 2,
    VMAR_MLP_PROPOSAL_LIMIT = 3
} vmar_mlp_run_status;

typedef struct vmar_mlp_training_result {
    vmar_mlp_run_status status;
    size_t parameter_count;
    double *memory; /* length parameter_count, owned by result */
    double final_time;
    size_t accepted, rejected, attempts, field_evaluations;
    double initial_loss, final_loss;
    size_t trace_count;
    vmar_mlp_trace_point *trace; /* includes initial point at index 0 */
} vmar_mlp_training_result;

/* On success returns VMAR_OK even if the controller exhausts proposals;
 * inspect result->status. Invalid args leave the model untouched. If an
 * internal numerical error occurs after accepted steps, prior committed
 * steps are not rolled back; *out_result remains NULL. Single-threaded API.
 */
vmar_status vmar_mlp_train(vmar_mlp_model *model, const double *x,
                            const double *target, size_t samples,
                            const vmar_mlp_training_config *config,
                            vmar_mlp_training_result **out_result);
void vmar_mlp_training_result_free(vmar_mlp_training_result *result);

#ifdef __cplusplus
}
#endif
#endif
