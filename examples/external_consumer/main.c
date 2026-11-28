#include "vmar_mlp/mlp.h"
#include <stdio.h>

int main(void) {
    const size_t widths[] = {2, 3, 1};
    const vmar_activation acts[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
    vmar_mlp_model *model = vmar_mlp_create(widths, 3, acts, 7);
    if (!model) return 1;
    const double observation[] = {0.25, -0.5};
    double prediction = 0.0;
    vmar_status result = vmar_mlp_predict(model, observation, &prediction);
    if (result == VMAR_OK) {
        printf("parameters=%zu,prediction=%.12f\n",
               vmar_mlp_parameter_count(model), prediction);
    }
    vmar_mlp_free(model);
    return result == VMAR_OK ? 0 : 1;
}
