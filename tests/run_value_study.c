/* G1.0-E: descriptive functional study, no superiority claim.
 * CSV stdout permits inspection without additional numerical packages.
 * The data and initial conditions match run_R_mlp_value_study.R.
 */
#include "vmar_mlp/dynamics.h"

#include <math.h>
#include <stdio.h>

typedef struct study_architecture {
    const char *id;
    size_t widths[3];
} study_architecture;

static int one_run(const study_architecture *arch, vmar_integrator method,
                   double memory0, vmar_mlp_mode mode) {
    const vmar_activation acts[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
    vmar_mlp_model *network = vmar_mlp_create(arch->widths, 3, acts, 42);
    if (!network) return 1;
    const size_t p = vmar_mlp_parameter_count(network);
    const size_t nin = arch->widths[0], nout = arch->widths[2];
    double x[12], y[8], memory[22];
    for (size_t s = 0; s < 4; ++s) {
        for (size_t j = 0; j < nin; ++j)
            x[s*nin+j] = ((double)(s+1)-2.5)*0.25 + (double)j*0.1;
        for (size_t j = 0; j < nout; ++j)
            y[s*nout+j] = ((double)(((s+1)+(j+1))%3)-1)*0.3;
    }
    for (size_t i = 0; i < p; ++i) {
        vmar_mlp_parameters(network)[i] =
            ((double)(i+1)-(double)(p+1)/2)*0.025+
            ((double)((i+1)%3)-1)*0.003;
        memory[i] = memory0;
    }
    double initial_loss, current_loss, gradient[22];
    if (vmar_mlp_loss_gradient(network, x, y, 4,
                               &initial_loss, gradient) != VMAR_OK) {
        vmar_mlp_free(network); return 1;
    }
    double time = 0, coupling_sum = 0;
    size_t step_id = 0, accepted = 0, rejected = 0, attempts = 0;
    size_t evaluations = 0, observations = 0;
    const char *status = "reached_target";
    vmar_mlp_dynamics dynamics = {mode, 0.8, 1.5, 0.2,
                                   {0, 0.5, 6, 0, 0}};
    for (size_t proposal = 0; proposal < 200; ++proposal) {
        double remaining = 0.5-time;
        if (remaining <= 1e-12) break;
        const double step = remaining < 0.05 ? remaining : 0.05;
        vmar_mlp_observation report;
        if (vmar_mlp_dynamic_step(network, x, y, 4, method, &dynamics,
                                  step, memory, p, &time, &step_id,
                                  &report) != VMAR_OK) {
            vmar_mlp_free(network); return 1;
        }
        accepted += (size_t)report.accepted;
        rejected += report.rejected;
        attempts += report.attempts;
        evaluations += report.field_evaluations;
        coupling_sum += report.coupling_term_norm_before;
        ++observations;
        if (!report.accepted) { status = "exhausted_control"; break; }
    }
    if (time < 0.5-1e-12 && status[0] == 'r') status = "proposal_limit";
    if (vmar_mlp_loss_gradient(network, x, y, 4,
                               &current_loss, gradient) != VMAR_OK) {
        vmar_mlp_free(network); return 1;
    }
    double memory_norm = 0;
    for (size_t i = 0; i < p; ++i) memory_norm = hypot(memory_norm, memory[i]);
    printf("%s,%s,%.1f,M%d,%.17g,%.17g,%.17g,%.17g,%d,%s,%zu,%zu,%zu,%zu,%.17g,%.17g\n",
           arch->id, method == VMAR_EULER ? "euler" : "rk4", memory0,
           (int)mode-1, initial_loss, current_loss, current_loss-initial_loss,
           time, time >= 0.5-1e-12 ? 1 : 0, status, accepted, rejected,
           attempts, evaluations, memory_norm, coupling_sum/observations);
    vmar_mlp_free(network);
    return 0;
}

int main(void) {
    const study_architecture shapes[] = {
        {"net232", {2,3,2}}, {"net321", {3,2,1}}
    };
    puts("architecture,method,memory0,mode,initial_loss,final_loss,delta_loss,time_final,reached_target,status,accepted,rejected,attempts,field_evaluations,memory_norm_final,mean_coupling_term");
    for (size_t s = 0; s < 2; ++s)
        for (int integrator = VMAR_EULER; integrator <= VMAR_RK4; ++integrator)
            for (int sign = -1; sign <= 1; sign += 2)
                for (int mode = VMAR_MLP_M0; mode <= VMAR_MLP_M3; ++mode)
                    if (one_run(&shapes[s], (vmar_integrator)integrator,
                                sign*0.2, (vmar_mlp_mode)mode)) return 1;
    return 0;
}
