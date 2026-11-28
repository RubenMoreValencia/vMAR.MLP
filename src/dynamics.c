#include "vmar_mlp/dynamics.h"
#include "mlp_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct mlp_augmented_field {
    const vmar_mlp_model *model;
    const double *x, *target;
    size_t samples, parameters;
    vmar_mlp_mode mode;
    double eta, tau, coupling;
} mlp_augmented_field;

static vmar_status dynamic_field(double time, const double *state,
                                 size_t dimension, double *out, void *context) {
    (void)time;
    mlp_augmented_field *field = context;
    const size_t p = field->parameters;
    if (dimension != (field->mode == VMAR_MLP_M0 ? p : 2*p)) return VMAR_ERR_DIMENSION;
    double loss;
    vmar_status status = vmar_mlp_internal_gradient(field->model, state,
                                       field->x, field->target, field->samples,
                                       &loss, out);
    if (status != VMAR_OK) return status;
    for (size_t i = 0; i < p; ++i) {
        const double gradient = out[i];
        if (field->mode != VMAR_MLP_M0) {
            const double memory = state[p+i];
            if (!isfinite(memory)) return VMAR_ERR_NUMERIC;
            out[p+i] = (gradient-memory)/field->tau;
            out[i] = -field->eta*(gradient +
                (field->mode >= VMAR_MLP_M2 ? field->coupling*memory : 0));
        } else out[i] = -field->eta*gradient;
        if (!isfinite(out[i]) ||
            (field->mode != VMAR_MLP_M0 && !isfinite(out[p+i]))) return VMAR_ERR_NUMERIC;
    }
    return VMAR_OK;
}

vmar_status vmar_mlp_dynamic_step(
    vmar_mlp_model *model, const double *x, const double *target,
    size_t samples, vmar_integrator method, const vmar_mlp_dynamics *dynamics,
    double step, double *memory, size_t memory_size,
    double *time, size_t *step_id, vmar_mlp_observation *observation) {

    if (!model || !dynamics || !memory || !time || !step_id || !observation ||
        !samples || !isfinite(*time) || !isfinite(step) || step <= 0 ||
        !isfinite(dynamics->eta) || dynamics->eta <= 0 ||
        !isfinite(dynamics->tau) || dynamics->tau <= 0 ||
        !isfinite(dynamics->coupling) || dynamics->coupling < 0 ||
        dynamics->mode < VMAR_MLP_M0 || dynamics->mode > VMAR_MLP_M3 ||
        *step_id == SIZE_MAX) return VMAR_ERR_ARGUMENT;
    const size_t p = vmar_mlp_parameter_count(model);
    if (p == 0 || p > SIZE_MAX/2 || memory_size != p) return VMAR_ERR_DIMENSION;
    for (size_t i = 0; i < p; ++i)
        if (!isfinite(memory[i])) return VMAR_ERR_NUMERIC;
    const size_t dimension = dynamics->mode == VMAR_MLP_M0 ? p : 2*p;
    size_t workspace_count;
    vmar_status status = vmar_workspace_required(method, dimension, &workspace_count);
    if (status != VMAR_OK) return status;
    if (workspace_count > SIZE_MAX/sizeof(double) ||
        dimension > SIZE_MAX/sizeof(double)) return VMAR_ERR_DIMENSION;

    double *state = malloc(dimension*sizeof(double));
    double *candidate = malloc(dimension*sizeof(double));
    double *workspace = malloc(workspace_count*sizeof(double));
    double *gradient = malloc(p*sizeof(double));
    if (!state || !candidate || !workspace || !gradient) {
        free(state); free(candidate); free(workspace); free(gradient);
        return VMAR_ERR_WORKSPACE;
    }
    memcpy(state, vmar_mlp_parameters(model), p*sizeof(double));
    if (dimension == 2*p) memcpy(state+p, memory, p*sizeof(double));
    double old_loss;
    status = vmar_mlp_internal_gradient(model, state, x, target, samples, &old_loss, gradient);
    if (status != VMAR_OK) goto cleanup;

    double grad_norm=0, memory_norm=0;
    for (size_t i = 0; i < p; ++i) {
        grad_norm = hypot(grad_norm, gradient[i]);
        memory_norm = hypot(memory_norm, memory[i]);
    }
    vmar_mlp_observation report = {0};
    report.time_before = *time;
    report.time_after = *time;
    report.requested_step = step;
    report.effective_step = step;
    report.loss_before = report.loss_after = old_loss;
    report.gradient_norm_before = grad_norm;
    report.memory_norm_before = memory_norm;
    report.coupling_term_norm_before = dynamics->mode >= VMAR_MLP_M2 ?
                                      dynamics->eta*dynamics->coupling*memory_norm : 0;

    mlp_augmented_field field = {model, x, target, samples, p,
                                  dynamics->mode, dynamics->eta,
                                  dynamics->tau, dynamics->coupling};
    double trial_step = step;
    size_t attempts = 1;
    if (dynamics->mode == VMAR_MLP_M3) {
        const vmar_control_policy *control = &dynamics->control;
        if (!isfinite(control->reduction) || control->reduction <= 0 ||
            control->reduction >= 1 || !control->max_attempts ||
            !isfinite(control->loss_tolerance) || control->loss_tolerance < 0 ||
            !isfinite(control->memory_threshold) || control->memory_threshold < 0) {
            status = VMAR_ERR_ARGUMENT;
            goto cleanup;
        }
        attempts = control->max_attempts;
        if (control->memory_threshold > 0) {
            double max_abs = 0;
            for (size_t i = 0; i < p; ++i)
                if (fabs(memory[i]) > max_abs) max_abs = fabs(memory[i]);
            if (max_abs > control->memory_threshold)
                trial_step *= control->reduction;
        }
    }
    for (size_t k = 0; k < attempts; ++k) {
        if (!isfinite(trial_step) || trial_step <= 0 || !isfinite(*time+trial_step)) {
            status = VMAR_ERR_NUMERIC;
            goto cleanup;
        }
        status = vmar_step(method, *time, trial_step, dynamic_field, &field,
                           state, dimension, workspace, workspace_count, candidate);
        if (status != VMAR_OK) goto cleanup;
        double next_loss;
        status = vmar_mlp_internal_gradient(model, candidate, x, target,
                                            samples, &next_loss, gradient);
        if (status != VMAR_OK) goto cleanup;
        report.attempts++;
        report.field_evaluations += method == VMAR_EULER ? 1 : 4;
        report.effective_step = trial_step;
        report.loss_after = next_loss;
        if (dynamics->mode != VMAR_MLP_M3 ||
            next_loss <= old_loss+dynamics->control.loss_tolerance) {
            memcpy(vmar_mlp_parameters(model), candidate, p*sizeof(double));
            if (dimension == 2*p) memcpy(memory, candidate+p, p*sizeof(double));
            *time += trial_step;
            ++*step_id;
            report.accepted = 1;
            report.time_after = *time;
            break;
        }
        ++report.rejected;
        trial_step *= dynamics->control.reduction;
    }
    if (!report.accepted) report.loss_after = old_loss; /* confirmed state */
    *observation = report;

cleanup:
    free(state); free(candidate); free(workspace); free(gradient);
    return status;
}
