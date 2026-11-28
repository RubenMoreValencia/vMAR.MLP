#ifndef VMAR_MLP_RECOVERY_H
#define VMAR_MLP_RECOVERY_H

#include "vmar_mlp/mlp.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Evaluate Q_theta(state, action) for all allowed actions. The network must
 * have input width state_width + action_width and output width one.
 * Actions are row-major. A NULL mask permits all actions. Output values are
 * written only after every prediction succeeds; choice is zero-based.
 * No network parameters, training time, or neural memory are modified. */
vmar_status vmar_mlp_evaluate_actions(
    const vmar_mlp_model *network, const double *state, size_t state_width,
    const double *actions, size_t action_width, size_t action_count,
    const unsigned char *allowed, double *values, size_t *choice);

/* Construct sample-major supervised windows. series is time-major with
 * channels adjacent, x has (n-lag-horizon+1)*lag*channels elements, y has
 * (n-lag-horizon+1)*channels elements. Target at t+lag+horizon-1.
 * No learning-time dynamics or neural memory are involved. */
vmar_status vmar_mlp_temporal_windows(
    const double *series, size_t observations, size_t channels,
    size_t lag, size_t horizon, double *x, double *y);

#ifdef __cplusplus
}
#endif
#endif
