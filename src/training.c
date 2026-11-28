#include "vmar_mlp/training.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

void vmar_mlp_training_result_free(vmar_mlp_training_result *result) {
    if (!result) return;
    free(result->memory);
    free(result->trace);
    free(result);
}

vmar_status vmar_mlp_train(vmar_mlp_model *model, const double *x,
                            const double *target, size_t samples,
                            const vmar_mlp_training_config *config,
                            vmar_mlp_training_result **out_result) {
    if (!out_result) return VMAR_ERR_ARGUMENT;
    *out_result = NULL;
    if (!model || !config || !x || !target || !samples ||
        !isfinite(config->initial_memory) || !isfinite(config->initial_time) ||
        !isfinite(config->target_time) ||
        config->target_time <= config->initial_time ||
        !isfinite(config->nominal_step) || config->nominal_step <= 0 ||
        !config->max_proposals || config->max_proposals == SIZE_MAX ||
        (config->max_proposals+1) > SIZE_MAX/sizeof(vmar_mlp_trace_point))
        return VMAR_ERR_ARGUMENT;
    const size_t p = vmar_mlp_parameter_count(model);
    if (!p || p > SIZE_MAX/sizeof(double)) return VMAR_ERR_DIMENSION;

    vmar_mlp_training_result *result = calloc(1, sizeof *result);
    if (!result) return VMAR_ERR_WORKSPACE;
    result->parameter_count = p;
    result->memory = malloc(p*sizeof(double));
    result->trace = calloc(config->max_proposals+1, sizeof(vmar_mlp_trace_point));
    double *gradient = malloc(p*sizeof(double));
    if (!result->memory || !result->trace || !gradient) {
        free(gradient); vmar_mlp_training_result_free(result);
        return VMAR_ERR_WORKSPACE;
    }
    for (size_t i = 0; i < p; ++i) result->memory[i] = config->initial_memory;
    vmar_status status = vmar_mlp_loss_gradient(model,x,target,samples,
                                                &result->initial_loss, gradient);
    if (status != VMAR_OK) goto fail;
    result->final_loss = result->initial_loss;
    result->final_time = config->initial_time;
    result->status = VMAR_MLP_PROPOSAL_LIMIT;
    result->trace_count = 1;
    vmar_mlp_trace_point *initial = &result->trace[0];
    initial->time = result->final_time;
    initial->loss = result->initial_loss;
    for (size_t i=0;i<p;++i) {
        initial->gradient_norm = hypot(initial->gradient_norm, gradient[i]);
        initial->memory_norm = hypot(initial->memory_norm, result->memory[i]);
    }
    size_t step_id = 0;
    for (size_t k=0;k<config->max_proposals;++k) {
        const double remaining = config->target_time-result->final_time;
        if (remaining <= 1e-12) { result->status = VMAR_MLP_REACHED_TARGET; break; }
        const double step = remaining < config->nominal_step ?
                            remaining : config->nominal_step;
        vmar_mlp_observation observation;
        status = vmar_mlp_dynamic_step(model,x,target,samples,
                                      config->integrator,&config->dynamics,
                                      step,result->memory,p,&result->final_time,
                                      &step_id,&observation);
        if (status != VMAR_OK) goto fail;
        result->accepted += (size_t)observation.accepted;
        result->rejected += observation.rejected;
        result->attempts += observation.attempts;
        result->field_evaluations += observation.field_evaluations;
        vmar_mlp_trace_point *point = &result->trace[result->trace_count++];
        point->proposal_id = k+1;
        point->time = result->final_time;
        point->loss = observation.loss_after;
        point->gradient_norm = observation.gradient_norm_before;
        point->memory_norm = observation.memory_norm_before;
        point->coupling_norm = observation.coupling_term_norm_before;
        point->effective_step = observation.effective_step;
        point->accepted = observation.accepted;
        point->rejected = observation.rejected;
        point->field_evaluations = observation.field_evaluations;
        result->final_loss = observation.loss_after;
        if (!observation.accepted) {
            result->status = VMAR_MLP_CONTROL_EXHAUSTED;
            break;
        }
    }
    if (result->final_time >= config->target_time-1e-12)
        result->status = VMAR_MLP_REACHED_TARGET;
    free(gradient);
    *out_result = result;
    return VMAR_OK;

fail:
    free(gradient);
    vmar_mlp_training_result_free(result);
    return status;
}
