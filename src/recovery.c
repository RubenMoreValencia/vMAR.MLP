#include "vmar_mlp/recovery.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int finite_data(const double *x, size_t n) {
    if (!x) return 0;
    for (size_t i = 0; i < n; ++i) if (!isfinite(x[i])) return 0;
    return 1;
}

vmar_status vmar_mlp_evaluate_actions(
    const vmar_mlp_model *network, const double *state, size_t state_width,
    const double *actions, size_t action_width, size_t action_count,
    const unsigned char *allowed, double *values, size_t *choice) {
    if (!network || !state_width || !action_width || !action_count ||
        !values || !choice || state_width > SIZE_MAX - action_width ||
        action_count > SIZE_MAX / action_width ||
        vmar_mlp_input_width(network) != state_width + action_width ||
        vmar_mlp_output_width(network) != 1 ||
        !finite_data(state, state_width) ||
        !finite_data(actions, action_count * action_width)) return VMAR_ERR_ARGUMENT;
    size_t permitted = 0;
    for (size_t i = 0; i < action_count; ++i)
        if (!allowed || allowed[i]) ++permitted;
    if (!permitted) return VMAR_ERR_ARGUMENT;
    if (state_width + action_width > SIZE_MAX / sizeof(double) ||
        action_count > SIZE_MAX / sizeof(double)) return VMAR_ERR_ARGUMENT;
    double *input = malloc((state_width + action_width) * sizeof(double));
    double *tmp = malloc(action_count * sizeof(double));
    if (!input || !tmp) {
        free(input); free(tmp);
        return VMAR_ERR_WORKSPACE;
    }
    memcpy(input, state, state_width * sizeof(double));
    size_t best = action_count;
    double maximum = -INFINITY;
    vmar_status status = VMAR_OK;
    for (size_t i = 0; i < action_count; ++i) {
        tmp[i] = NAN; /* masked actions are recorded as unavailable */
        if (allowed && !allowed[i]) continue;
        memcpy(input + state_width, actions + i * action_width,
               action_width * sizeof(double));
        status = vmar_mlp_predict(network, input, &tmp[i]);
        if (status != VMAR_OK) break;
        if (!isfinite(tmp[i])) { status = VMAR_ERR_ARGUMENT; break; }
        if (best == action_count || tmp[i] > maximum) {
            maximum = tmp[i]; best = i;
        }
    }
    if (status == VMAR_OK) {
        memcpy(values, tmp, action_count * sizeof(double));
        *choice = best;
    }
    free(input); free(tmp);
    return status;
}

vmar_status vmar_mlp_temporal_windows(
    const double *series, size_t observations, size_t channels,
    size_t lag, size_t horizon, double *x, double *y) {
    if (!channels || !lag || !horizon || lag > observations ||
        horizon > observations - lag ||
        observations > SIZE_MAX / channels ||
        lag > SIZE_MAX / channels || !x || !y ||
        !finite_data(series, observations * channels)) return VMAR_ERR_ARGUMENT;
    const size_t rows = observations - lag - horizon + 1;
    if (rows > SIZE_MAX / (lag * channels) ||
        rows * lag * channels > SIZE_MAX / sizeof(double) ||
        rows > SIZE_MAX / channels ||
        rows * channels > SIZE_MAX / sizeof(double)) return VMAR_ERR_ARGUMENT;
    for (size_t r = 0; r < rows; ++r) {
        memcpy(x + r * lag * channels, series + r * channels,
               lag * channels * sizeof(double));
        memcpy(y + r * channels, series + (r + lag + horizon - 1) * channels,
               channels * sizeof(double));
    }
    return VMAR_OK;
}
