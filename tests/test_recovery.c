#include "vmar_mlp/recovery.h"
#include <assert.h>
#include <math.h>
#include <string.h>

int main(void) {
    const size_t widths[] = {3, 1};
    const vmar_activation acts[] = {VMAR_ACT_IDENTITY};
    vmar_mlp_model *net = vmar_mlp_create(widths, 2, acts, 7);
    assert(net);
    double *p = vmar_mlp_parameters(net);
    p[0] = 1.; p[1] = 2.; p[2] = 3.; p[3] = 0.;
    const double state[] = {1., 2.};
    const double actions[] = {0., 1., 2.};
    double values[3] = {-1, -1, -1};
    size_t choice = 99;
    assert(vmar_mlp_evaluate_actions(net, state, 2, actions, 1, 3,
                                     NULL, values, &choice) == VMAR_OK);
    assert(values[0] == 5. && values[1] == 8. && values[2] == 11.);
    assert(choice == 2);
    const unsigned char mask[] = {1, 1, 0};
    assert(vmar_mlp_evaluate_actions(net, state, 2, actions, 1, 3,
                                     mask, values, &choice) == VMAR_OK);
    assert(choice == 1 && isnan(values[2]));
    const unsigned char none[] = {0, 0, 0};
    const size_t retained = choice;
    assert(vmar_mlp_evaluate_actions(net, state, 2, actions, 1, 3,
                                     none, values, &choice) == VMAR_ERR_ARGUMENT);
    assert(choice == retained);
    assert(p[0] == 1. && p[2] == 3.);
    vmar_mlp_free(net);

    const double series[] = {1, 10, 2, 20, 3, 30, 4, 40, 5, 50};
    double x[8] = {0}, y[4] = {0};
    assert(vmar_mlp_temporal_windows(series, 5, 2, 2, 2, x, y) == VMAR_OK);
    const double expected_x[] = {1, 10, 2, 20, 2, 20, 3, 30};
    const double expected_y[] = {4, 40, 5, 50};
    assert(memcmp(x, expected_x, sizeof x) == 0);
    assert(memcmp(y, expected_y, sizeof y) == 0);
    assert(vmar_mlp_temporal_windows(series, 5, 2, 4, 2, x, y) == VMAR_ERR_ARGUMENT);
    return 0;
}
