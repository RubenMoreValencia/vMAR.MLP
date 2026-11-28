#include "vmar_mlp/mlp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct parity_case {
    const char *id;
    size_t widths[3], parameters, rows;
} parity_case;

static parity_case cases[] = {
    {"net232", {2, 3, 2}, 17, 0},
    {"net321", {3, 2, 1}, 11, 0},
    {"net242", {2, 4, 2}, 22, 0}
};

static int close_to(double actual, double expected) {
    return isfinite(actual) && isfinite(expected) &&
           fabs(actual-expected) <= 2e-10 * (1 + fabs(expected));
}

static int validate_row(const char *id, const char *method,
                        const char *kind, size_t index, double expected) {
    parity_case *p = NULL;
    for (size_t i = 0; i < 3; ++i) {
        if (!strcmp(cases[i].id, id)) { p = &cases[i]; break; }
    }
    if (!p || (strcmp(method, "euler") && strcmp(method, "rk4"))) return 0;
    const vmar_activation acts[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
    vmar_mlp_model *net = vmar_mlp_create(p->widths, 3, acts, 42);
    if (!net) return 0;
    const size_t nin = p->widths[0], nout = p->widths[2];
    const size_t n = vmar_mlp_parameter_count(net);
    if (n != p->parameters) { vmar_mlp_free(net); return 0; }
    for (size_t i = 0; i < n; ++i)
        vmar_mlp_parameters(net)[i] = ((double)(i+1)-(double)(n+1)/2)*0.025 +
                                      ((double)((i+1)%3)-1)*0.003;
    double x[9], y[6];
    for (size_t s = 0; s < 3; ++s) {
        for (size_t j = 0; j < nin; ++j)
            x[s*nin+j] = ((double)(s+1)-2)*0.25 + (double)j*0.1;
        for (size_t j = 0; j < nout; ++j)
            y[s*nout+j] = ((double)(((s+1)+(j+1))%3)-1)*0.3;
    }
    double prediction[2], gradient[22], loss;
    int ok = (vmar_mlp_predict(net, x, prediction) == VMAR_OK &&
              vmar_mlp_loss_gradient(net, x, y, 3, &loss, gradient) == VMAR_OK);
    if (ok && !strcmp(kind, "prediction"))
        ok = index >= 1 && index <= nout && close_to(prediction[index-1], expected);
    else if (ok && !strcmp(kind, "loss"))
        ok = index == 1 && close_to(loss, expected);
    else if (ok && !strcmp(kind, "gradient"))
        ok = index >= 1 && index <= n && close_to(gradient[index-1], expected);
    else if (ok && !strcmp(kind, "next_theta")) {
        const vmar_integrator integrator = !strcmp(method, "euler") ? VMAR_EULER : VMAR_RK4;
        ok = index >= 1 && index <= n &&
             vmar_mlp_step(net, x, y, 3, integrator, 0, 0.05, 0.8) == VMAR_OK &&
             close_to(vmar_mlp_parameters(net)[index-1], expected);
    } else ok = 0;
    if (ok) ++p->rows;
    vmar_mlp_free(net);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Usage: %s parity.csv\n", argv[0]); return 2; }
    FILE *input = fopen(argv[1], "r");
    if (!input) { perror(argv[1]); return 2; }
    char line[512], id[64], method[32], kind[32], extra;
    size_t index, rows = 0, failed = 0;
    if (!fgets(line, sizeof line, input) ||
        strcmp(line, "case_id,method,kind,index,expected\n")) {
        fprintf(stderr, "Unexpected CSV header\n"); fclose(input); return 2;
    }
    while (fgets(line, sizeof line, input)) {
        double expected;
        if (sscanf(line, "%63[^,],%31[^,],%31[^,],%zu,%lf %c",
                   id, method, kind, &index, &expected, &extra) != 5 ||
            !validate_row(id, method, kind, index, expected)) {
            fprintf(stderr, "PARITY FAIL row %zu: %s", rows + 1, line);
            ++failed;
        }
        ++rows;
    }
    fclose(input);
    for (size_t i = 0; i < 3; ++i) {
        const size_t expected_rows = 2 * (cases[i].widths[2] + 1 + 2*cases[i].parameters);
        if (cases[i].rows != expected_rows) {
            fprintf(stderr, "Incomplete fixture for %s: %zu/%zu\n",
                    cases[i].id, cases[i].rows, expected_rows);
            ++failed;
        }
    }
    printf("vMAR.MLP R-C23 parity: %zu rows, %zu failures\n", rows, failed);
    return failed ? 1 : 0;
}
