#include "vmar_mlp/mlp.h"
#include <math.h>
#include <stdio.h>

static int failures = 0, checks = 0;
static void check(int yes, const char *label) {
    ++checks;
    if (!yes) { ++failures; fprintf(stderr, "FAIL: %s\n", label); }
}

int main(void) {
    const size_t widths[] = {2, 3, 2};
    const vmar_activation acts[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
    vmar_mlp_model *m = vmar_mlp_create(widths, 3, acts, 42);
    vmar_mlp_model *again = vmar_mlp_create(widths, 3, acts, 42);
    check(m != NULL && again != NULL, "constructor");
    if (!m || !again) return 1;
    check(vmar_mlp_parameter_count(m) == 17, "17 parameters");
    check(vmar_mlp_input_width(m) == 2 && vmar_mlp_output_width(m) == 2, "2-3-2 widths");
    const double *theta = vmar_mlp_parameters(m);
    for (size_t i = 0; i < 17; ++i)
        check(theta[i] == vmar_mlp_parameters(again)[i], "deterministic seed");
    const double x[] = {0, 0, 0, 1, 1, 0, 1, 1};
    const double y[] = {0, 0, 1, 0, 1, 0, 0, 1};
    double prediction[2], gradient[17], initial;
    check(vmar_mlp_predict(m, x, prediction) == VMAR_OK, "forward");
    check(isfinite(prediction[0]) && isfinite(prediction[1]), "vector output");
    check(vmar_mlp_loss_gradient(m, x, y, 4, &initial, gradient) == VMAR_OK, "gradient");
    check(isfinite(initial) && initial > 0, "loss");
    for (size_t i = 0; i < 17; ++i) {
        const double old = vmar_mlp_parameters(m)[i], epsilon = 1e-5;
        double lp, lm, temp[17];
        vmar_mlp_parameters(m)[i] = old + epsilon;
        check(vmar_mlp_loss_gradient(m, x, y, 4, &lp, temp) == VMAR_OK, "positive finite diff");
        vmar_mlp_parameters(m)[i] = old - epsilon;
        check(vmar_mlp_loss_gradient(m, x, y, 4, &lm, temp) == VMAR_OK, "negative finite diff");
        vmar_mlp_parameters(m)[i] = old;
        check(fabs((lp-lm)/(2*epsilon) - gradient[i]) < 1e-7, "analytic gradient agreement");
    }
    check(vmar_mlp_step(m, x, y, 4, VMAR_EULER, 0, 0.1, 1.0) == VMAR_OK, "Euler step");
    check(vmar_mlp_step(m, x, y, 4, VMAR_RK4, 0.1, 0.1, 1.0) == VMAR_OK, "RK4 step");
    double final_loss;
    check(vmar_mlp_loss_gradient(m, x, y, 4, &final_loss, gradient) == VMAR_OK, "final gradient");
    check(final_loss < initial, "learning improves fixture loss");
    check(vmar_mlp_step(m, x, y, 4, VMAR_RK4, 0.2, -0.1, 1.0) != VMAR_OK, "invalid step rejected");
    vmar_mlp_free(m); vmar_mlp_free(again);
    /* Configurability check: variable input, hidden and output sizes. */
    const size_t shapes[][3] = {{3, 2, 1}, {2, 4, 2}};
    const size_t counts[] = {11, 22};
    for (size_t k = 0; k < 2; ++k) {
        vmar_mlp_model *other = vmar_mlp_create(shapes[k], 3, acts, 42);
        check(other != NULL, "alternate shape constructor");
        if (!other) continue;
        check(vmar_mlp_parameter_count(other) == counts[k], "alternate parameter layout");
        double inputs[3] = {0.1, -0.2, 0.3};
        double outputs[2] = {0};
        check(vmar_mlp_predict(other, inputs, outputs) == VMAR_OK, "alternate vector prediction");
        check(isfinite(outputs[0]), "alternate finite output");
        vmar_mlp_free(other);
    }
    printf("vMAR.MLP C23 configurable networks: %d assertions, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
