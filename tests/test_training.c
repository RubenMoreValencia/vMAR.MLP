#include "vmar_mlp/training.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    const size_t widths[] = {2, 3, 2};
    const vmar_activation acts[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
    const double x[] = {0, 0, 0, 1, 1, 0, 1, 1};
    const double y[] = {0, 0, 1, 0, 1, 0, 0, 1};
    vmar_mlp_model *m0 = vmar_mlp_create(widths, 3, acts, 42);
    vmar_mlp_model *m1 = vmar_mlp_create(widths, 3, acts, 42);
    vmar_mlp_training_result *r0 = NULL, *r1 = NULL;
    vmar_mlp_training_config config = {
        .integrator = VMAR_RK4,
        .dynamics = {VMAR_MLP_M0, 0.8, 1.5, 0,
                     {0, 0.5, 6, 0, 0}},
        .initial_memory = 0.2,
        .initial_time = 0,
        .target_time = 0.5,
        .nominal_step = 0.05,
        .max_proposals = 20
    };
    int errors = 0;
    if (!m0 || !m1 ||
        vmar_mlp_train(m0, x, y, 4, &config, &r0) != VMAR_OK || !r0)
        { errors++; goto finish; }
    config.dynamics.mode = VMAR_MLP_M1;
    if (vmar_mlp_train(m1, x, y, 4, &config, &r1) != VMAR_OK || !r1)
        { errors++; goto finish; }
    if (r0->status != VMAR_MLP_REACHED_TARGET ||
        r1->status != VMAR_MLP_REACHED_TARGET ||
        r0->trace_count != 11 || r1->trace_count != 11 ||
        r1->accepted != 10 || r1->field_evaluations != 40 ||
        fabs(r1->final_time-0.5) > 1e-12 ||
        !(r1->final_loss < r1->initial_loss)) errors++;
    for (size_t i=0; i<vmar_mlp_parameter_count(m0); ++i)
        if (fabs(vmar_mlp_parameters(m0)[i]-vmar_mlp_parameters(m1)[i]) > 1e-12)
            errors++;
    if (r1->trace[0].proposal_id != 0 ||
        r1->trace[10].proposal_id != 10) errors++;
finish:
    vmar_mlp_training_result_free(r0);
    vmar_mlp_training_result_free(r1);
    vmar_mlp_free(m0); vmar_mlp_free(m1);
    printf("vMAR.MLP training API: %s\n", errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
