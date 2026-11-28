#include "vmar_mlp/recovery.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct parity_values {
    const char *id, *kind;
    double data[48];
    unsigned char seen[48];
    size_t length;
} parity_values;

static parity_values fixtures[] = {
    {.id="qlinear", .kind="value", .length=3},
    {.id="qlinear", .kind="choice", .length=1},
    {.id="qhidden", .kind="value", .length=3},
    {.id="qhidden", .kind="choice", .length=1},
    {.id="time2", .kind="x", .length=8},
    {.id="time2", .kind="y", .length=4},
    {.id="time3", .kind="x", .length=36},
    {.id="time3", .kind="y", .length=12}
};

static int generate_c_values(void) {
    size_t widths1[] = {3, 1};
    vmar_activation acts1[] = {VMAR_ACT_IDENTITY};
    vmar_mlp_model *m = vmar_mlp_create(widths1, 2, acts1, 12);
    if (!m) return 0;
    double *theta = vmar_mlp_parameters(m);
    theta[0] = 1; theta[1] = 2; theta[2] = 3; theta[3] = 0;
    const double state1[] = {1,2}, actions1[] = {0,1,2};
    size_t choice;
    int ok = vmar_mlp_evaluate_actions(m, state1, 2, actions1, 1, 3,
                                       NULL, fixtures[0].data, &choice) == VMAR_OK;
    fixtures[1].data[0] = (double)(choice + 1);
    vmar_mlp_free(m);
    if (!ok) return 0;

    size_t widths2[] = {3, 2, 1};
    vmar_activation acts2[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
    m = vmar_mlp_create(widths2, 3, acts2, 12);
    if (!m) return 0;
    theta = vmar_mlp_parameters(m);
    const size_t n = vmar_mlp_parameter_count(m);
    for (size_t i = 0; i < n; ++i)
        theta[i] = ((double)(i+1) - ((double)n+1)/2)*0.025;
    const double state2[] = {-0.3,0.7}, actions2[] = {-1,0,0.5,1};
    const unsigned char allowed[] = {1,0,1,1};
    double all_values[4];
    ok = vmar_mlp_evaluate_actions(m, state2, 2, actions2, 1, 4,
                                    allowed, all_values, &choice) == VMAR_OK;
    if (ok) {
        fixtures[2].data[0] = all_values[0];
        fixtures[2].data[1] = all_values[2];
        fixtures[2].data[2] = all_values[3];
        fixtures[3].data[0] = (double)(choice + 1);
    }
    vmar_mlp_free(m);
    if (!ok) return 0;

    const double series2[] = {1,10,2,20,3,30,4,40,5,50};
    ok = vmar_mlp_temporal_windows(series2, 5, 2, 2, 2,
          fixtures[4].data, fixtures[5].data) == VMAR_OK;
    if (!ok) return 0;
    double series3[21];
    for (size_t t = 0; t < 7; ++t)
        for (size_t j = 0; j < 3; ++j)
            series3[t*3+j] = 10*(double)(t+1) + (double)(j+1)/10;
    return vmar_mlp_temporal_windows(series3, 7, 3, 3, 1,
           fixtures[6].data, fixtures[7].data) == VMAR_OK;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Usage: %s R_fixture.csv\n", argv[0]); return 2; }
    if (!generate_c_values()) { fprintf(stderr, "C computations failed\n"); return 2; }
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    char line[512], id[64], kind[32], extra;
    size_t index, rows = 0, failed = 0;
    if (!fgets(line, sizeof line, f) ||
        strcmp(line, "case_id,kind,index,expected\n")) {
        fprintf(stderr, "Invalid fixture header\n"); fclose(f); return 2;
    }
    while (fgets(line, sizeof line, f)) {
        double expected;
        parity_values *p = NULL;
        int parsed = sscanf(line, "%63[^,],%31[^,],%zu,%lf %c",
                            id, kind, &index, &expected, &extra);
        if (parsed == 4) for (size_t i = 0; i < sizeof fixtures/sizeof fixtures[0]; ++i)
            if (!strcmp(fixtures[i].id,id) && !strcmp(fixtures[i].kind,kind)) {
                p = &fixtures[i]; break;
            }
        if (!p || index == 0 || index > p->length || p->seen[index-1] ||
            !isfinite(expected) || !isfinite(p->data[index-1]) ||
            fabs(expected-p->data[index-1]) > 2e-10*(1+fabs(expected))) {
            fprintf(stderr, "PARITY FAIL row %zu: %s", rows+1, line);
            ++failed;
        } else p->seen[index-1] = 1;
        ++rows;
    }
    fclose(f);
    for (size_t i = 0; i < sizeof fixtures/sizeof fixtures[0]; ++i)
        for (size_t j = 0; j < fixtures[i].length; ++j)
            if (!fixtures[i].seen[j]) {
                fprintf(stderr, "Missing %s/%s coordinate %zu\n",
                        fixtures[i].id, fixtures[i].kind, j+1);
                ++failed;
            }
    if (rows != 68) ++failed;
    printf("G1.1-R independent R-C23 parity: %zu coordinates, %zu failures\n",
           rows, failed);
    return failed ? 1 : 0;
}
