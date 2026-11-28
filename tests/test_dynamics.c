#include "vmar_mlp/dynamics.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int checks = 0, failures = 0;
static void verify(int condition, const char *message) {
    ++checks;
    if (!condition) { ++failures; fprintf(stderr, "FAIL: %s\n", message); }
}

static void run_shape(const size_t widths[3], size_t expected_parameters) {
    const vmar_activation act[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
    const double x[] = {0.0, 0.1, -0.2, 0.2, -0.1, 0.3, 0.3, 0.2, -0.1};
    const double y[] = {0.1, -0.2, 0.1, 0.0, 0.2, -0.1};
    const size_t input = widths[0], output = widths[2];
    vmar_mlp_model *m0 = vmar_mlp_create(widths, 3, act, 42);
    vmar_mlp_model *m1 = vmar_mlp_create(widths, 3, act, 42);
    vmar_mlp_model *m2 = vmar_mlp_create(widths, 3, act, 42);
    vmar_mlp_model *m3 = vmar_mlp_create(widths, 3, act, 42);
    verify(m0 && m1 && m2 && m3, "model creation");
    if (!m0 || !m1 || !m2 || !m3) return;
    const size_t p = vmar_mlp_parameter_count(m0);
    verify(p == expected_parameters, "parameter count");
    double memory0[32] = {0}, memory1[32] = {0}, memory2[32] = {0}, memory3[32] = {0};
    for (size_t i = 0; i < p; ++i) {
        memory0[i] = memory1[i] = memory2[i] = memory3[i] = 0.05;
    }
    double t0=0, t1=0, t2=0, t3=0;
    size_t i0=0, i1=0, i2=0, i3=0;
    vmar_mlp_observation r0, r1, r2, r3;
    vmar_mlp_dynamics settings = {VMAR_MLP_M0, 0.8, 1.5, 0.2,
                                  {0, 0.5, 6, 0, 0}};
    /* Use the first `input` x coordinates and first `output` targets.
     * Samples=1 makes this valid for all checked layouts. */
    verify(vmar_mlp_dynamic_step(m0,x,y,1,VMAR_EULER,&settings,0.05,
                                 memory0,p,&t0,&i0,&r0) == VMAR_OK, "M0");
    settings.mode = VMAR_MLP_M1;
    verify(vmar_mlp_dynamic_step(m1,x,y,1,VMAR_EULER,&settings,0.05,
                                 memory1,p,&t1,&i1,&r1) == VMAR_OK, "M1");
    verify(r0.accepted && r1.accepted, "M0 M1 accepted");
    for (size_t i = 0; i < p; ++i) {
        verify(fabs(vmar_mlp_parameters(m0)[i] - vmar_mlp_parameters(m1)[i]) < 1e-14,
               "M1 observational theta equivalence");
        verify(memory0[i] == 0.05, "M0 memory unchanged");
    }
    int changed = 0;
    for (size_t i = 0; i < p; ++i) if (fabs(memory1[i]-0.05) > 1e-12) changed=1;
    verify(changed, "M1 memory observable");

    settings.mode = VMAR_MLP_M2;
    verify(vmar_mlp_dynamic_step(m2,x,y,1,VMAR_EULER,&settings,0.05,
                                 memory2,p,&t2,&i2,&r2) == VMAR_OK, "M2");
    verify(r2.accepted && r2.coupling_term_norm_before > 0, "M2 coupling observable");
    changed = 0;
    for (size_t i=0;i<p;++i)
        if (fabs(vmar_mlp_parameters(m2)[i]-vmar_mlp_parameters(m1)[i]) > 1e-12) changed=1;
    verify(changed, "M2 changes parameter field");

    settings.mode = VMAR_MLP_M3;
    settings.control.loss_tolerance = 1e6;
    verify(vmar_mlp_dynamic_step(m3,x,y,1,VMAR_RK4,&settings,0.05,
                                 memory3,p,&t3,&i3,&r3) == VMAR_OK, "M3");
    verify(r3.accepted && r3.field_evaluations == 4 && i3 == 1, "M3 committed");
    verify(r3.time_after == t3 && t3 > 0, "time observed");

    /* Control with impossible sufficient-decrease threshold must reject.
     * Even after exhausted retries, theta/memory/time remain unchanged. */
    settings.control.loss_tolerance = 0;
    settings.control.max_attempts = 2;
    settings.control.reduction = 0.5;
    settings.coupling = 1000;
    double old_theta[32], old_memory[32], old_time=t3;
    memcpy(old_theta,vmar_mlp_parameters(m3),p*sizeof(double));
    memcpy(old_memory,memory3,p*sizeof(double));
    verify(vmar_mlp_dynamic_step(m3,x,y,1,VMAR_EULER,&settings,2,
                                 memory3,p,&t3,&i3,&r3) == VMAR_OK, "M3 rejection operation");
    verify(!r3.accepted && r3.rejected == 2, "M3 exhausted attempts");
    if (!r3.accepted) {
        verify(t3 == old_time && i3 == 1, "rejection preserves time and id");
        verify(!memcmp(old_theta,vmar_mlp_parameters(m3),p*sizeof(double)),
               "rejection preserves theta");
        verify(!memcmp(old_memory,memory3,p*sizeof(double)),
               "rejection preserves memory");
    }
    verify(input > 0 && output > 0, "configurable shape");
    vmar_mlp_free(m0); vmar_mlp_free(m1);
    vmar_mlp_free(m2); vmar_mlp_free(m3);
}

int main(void) {
    const size_t shapes[][3] = {{2,3,2},{3,2,1},{2,4,2}};
    const size_t counts[] = {17,11,22};
    for (size_t i=0;i<3;++i) run_shape(shapes[i],counts[i]);
    printf("vMAR.MLP coupled dynamics: %d assertions, %d failures\n",checks,failures);
    return failures ? 1 : 0;
}
