#ifndef VMAR_MLP_INTERNAL_H
#define VMAR_MLP_INTERNAL_H

#include "vmar_mlp/mlp.h"

/* Internal, non-public evaluation of tentative parameter states. */
vmar_status vmar_mlp_internal_gradient(const vmar_mlp_model *model,
                                       const double *theta,
                                       const double *x, const double *target,
                                       size_t samples, double *loss,
                                       double *gradient);
#endif
