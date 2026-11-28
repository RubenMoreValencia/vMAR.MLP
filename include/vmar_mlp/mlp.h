#ifndef VMAR_MLP_MLP_H
#define VMAR_MLP_MLP_H

#include "vmar/neuron.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Caller owns widths and activations; the model copies both. The library
 * owns all allocations inside model. A NULL result means invalid input or
 * allocation failure. The caller must eventually call vmar_mlp_free(). */
typedef struct vmar_mlp_model vmar_mlp_model;
vmar_mlp_model *vmar_mlp_create(const size_t *widths, size_t width_count,
                                 const vmar_activation *activations,
                                 unsigned long long seed);
void vmar_mlp_free(vmar_mlp_model *model);
size_t vmar_mlp_parameter_count(const vmar_mlp_model *model);
size_t vmar_mlp_input_width(const vmar_mlp_model *model);
size_t vmar_mlp_output_width(const vmar_mlp_model *model);
/* Mutable values are exposed for reproducible initial conditions. Length is
 * parameter_count; each layer stores row-major weights then neuron biases. */
double *vmar_mlp_parameters(vmar_mlp_model *model);

/* prediction must hold output_width doubles. Inputs and outputs must not
 * overlap. The model is not safe for concurrent mutation/training. */
vmar_status vmar_mlp_predict(const vmar_mlp_model *model,
                              const double *input, double *prediction);
/* Full-batch mean squared error, averaged across samples and output units.
 * x is sample-major, target is sample-major. gradient has parameter_count
 * doubles. No change to model parameters occurs in this function. */
vmar_status vmar_mlp_loss_gradient(const vmar_mlp_model *model,
                                   const double *x, const double *target,
                                   size_t samples, double *loss,
                                   double *gradient);
/* Integrate dtheta/dt=-eta*gradient, invoking the existing vMAR core.
 * Accepted step only: error leaves model parameters unchanged.
 * Memory and feedback control are separate future composition contracts. */
vmar_status vmar_mlp_step(vmar_mlp_model *model,
                           const double *x, const double *target,
                           size_t samples, vmar_integrator integrator,
                           double time, double step, double eta);

#ifdef __cplusplus
}
#endif
#endif
