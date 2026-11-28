#include "mlp_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct vmar_mlp_model {
    size_t layers, parameters, max_width;
    size_t *widths, *offsets;
    vmar_activation *activations;
    double *theta;
};

static int finite_array(const double *x, size_t n) {
    if (!x) return 0;
    for (size_t i = 0; i < n; ++i) if (!isfinite(x[i])) return 0;
    return 1;
}

vmar_mlp_model *vmar_mlp_create(const size_t *widths, size_t width_count,
                                 const vmar_activation *activations,
                                 unsigned long long seed) {
    if (!widths || !activations || width_count < 2 || width_count > 128) return NULL;
    size_t count = 0, maximum = 0;
    for (size_t l = 0; l < width_count; ++l) {
        if (!widths[l] || widths[l] > 1000000) return NULL;
        if (widths[l] > maximum) maximum = widths[l];
        if (l) {
            double a, d;
            if (vmar_activation_evaluate(activations[l-1], 0, &a, &d) != VMAR_OK) return NULL;
            if (widths[l-1] > (SIZE_MAX / widths[l]) - 1) return NULL;
            const size_t increment = (widths[l-1] + 1) * widths[l];
            if (count > SIZE_MAX - increment) return NULL;
            count += increment;
        }
    }
    vmar_mlp_model *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->layers = width_count - 1;
    m->parameters = count;
    m->max_width = maximum;
    m->widths = malloc(width_count * sizeof(size_t));
    m->offsets = malloc(m->layers * sizeof(size_t));
    m->activations = malloc(m->layers * sizeof(vmar_activation));
    m->theta = malloc(count * sizeof(double));
    if (!m->widths || !m->offsets || !m->activations || !m->theta) {
        vmar_mlp_free(m);
        return NULL;
    }
    memcpy(m->widths, widths, width_count * sizeof(size_t));
    memcpy(m->activations, activations, m->layers * sizeof(vmar_activation));
    uint64_t s = (uint64_t)seed;
    size_t offset = 0;
    for (size_t l = 0; l < m->layers; ++l) {
        m->offsets[l] = offset;
        const size_t n = m->widths[l] * m->widths[l+1] + m->widths[l+1];
        for (size_t j = 0; j < n; ++j) {
            s = s * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
            m->theta[offset+j] = 0.2 * ((double)(s >> 11) / 9007199254740992.0 - 0.5);
        }
        offset += n;
    }
    return m;
}

void vmar_mlp_free(vmar_mlp_model *m) {
    if (!m) return;
    free(m->theta); free(m->activations); free(m->offsets); free(m->widths); free(m);
}
size_t vmar_mlp_parameter_count(const vmar_mlp_model *m) { return m ? m->parameters : 0; }
size_t vmar_mlp_input_width(const vmar_mlp_model *m) { return m ? m->widths[0] : 0; }
size_t vmar_mlp_output_width(const vmar_mlp_model *m) { return m ? m->widths[m->layers] : 0; }
double *vmar_mlp_parameters(vmar_mlp_model *m) { return m ? m->theta : NULL; }

/* Store per-layer activations and dphi/dz, with stride max_width. */
static vmar_status evaluate(const vmar_mlp_model *m, const double *theta,
                            const double *input, double *a, double *d) {
    const size_t stride = m->max_width;
    memcpy(a, input, m->widths[0] * sizeof(double));
    for (size_t l = 0; l < m->layers; ++l) {
        const size_t in = m->widths[l], out = m->widths[l+1];
        const double *p = theta + m->offsets[l];
        for (size_t j = 0; j < out; ++j) {
            double z = p[in * out + j];
            for (size_t i = 0; i < in; ++i) z += p[i * out + j] * a[l*stride+i];
            vmar_status status = vmar_activation_evaluate(m->activations[l], z,
                                      &a[(l+1)*stride+j], &d[l*stride+j]);
            if (status != VMAR_OK) return status;
        }
    }
    return VMAR_OK;
}

vmar_status vmar_mlp_predict(const vmar_mlp_model *m,
                              const double *input, double *prediction) {
    if (!m || !prediction || !finite_array(input, m->widths[0]) ||
        !finite_array(m->theta, m->parameters)) return VMAR_ERR_ARGUMENT;
    double *a = calloc((m->layers + 1) * m->max_width, sizeof(double));
    double *d = calloc(m->layers * m->max_width, sizeof(double));
    if (!a || !d) { free(a); free(d); return VMAR_ERR_WORKSPACE; }
    vmar_status s = evaluate(m, m->theta, input, a, d);
    if (s == VMAR_OK) memcpy(prediction, a + m->layers*m->max_width,
                            m->widths[m->layers]*sizeof(double));
    free(a); free(d);
    return s;
}

static vmar_status compute(const vmar_mlp_model *m, const double *theta,
                            const double *x, const double *target, size_t samples,
                            double *loss, double *gradient) {
    if (!m || !samples || !loss || !gradient ||
        !finite_array(theta, m->parameters) ||
        !finite_array(x, samples * m->widths[0]) ||
        !finite_array(target, samples * m->widths[m->layers])) return VMAR_ERR_ARGUMENT;
    const size_t stride = m->max_width, out_width = m->widths[m->layers];
    double *a = calloc((m->layers+1)*stride, sizeof(double));
    double *d = calloc(m->layers*stride, sizeof(double));
    double *delta = calloc(m->layers*stride, sizeof(double));
    if (!a || !d || !delta) { free(a); free(d); free(delta); return VMAR_ERR_WORKSPACE; }
    memset(gradient, 0, m->parameters * sizeof(double));
    double total = 0;
    vmar_status status = VMAR_OK;
    for (size_t s = 0; s < samples; ++s) {
        status = evaluate(m, theta, x+s*m->widths[0], a, d);
        if (status != VMAR_OK) break;
        for (size_t j = 0; j < out_width; ++j) {
            const double error = a[m->layers*stride+j] - target[s*out_width+j];
            total += error*error;
            delta[(m->layers-1)*stride+j] = (2.0 / (samples*out_width)) * error * d[(m->layers-1)*stride+j];
        }
        for (size_t l = m->layers; l-- > 0;) {
            const size_t in = m->widths[l], out = m->widths[l+1];
            const size_t offset = m->offsets[l];
            for (size_t i = 0; i < in; ++i)
                for (size_t j = 0; j < out; ++j)
                    gradient[offset+i*out+j] += a[l*stride+i] * delta[l*stride+j];
            for (size_t j = 0; j < out; ++j)
                gradient[offset+in*out+j] += delta[l*stride+j];
            if (l) for (size_t i = 0; i < in; ++i) {
                double sum = 0;
                for (size_t j = 0; j < out; ++j)
                    sum += theta[offset+i*out+j] * delta[l*stride+j];
                delta[(l-1)*stride+i] = sum*d[(l-1)*stride+i];
            }
        }
    }
    if (status == VMAR_OK) {
        total /= samples*out_width;
        if (!isfinite(total) || !finite_array(gradient, m->parameters)) status = VMAR_ERR_NUMERIC;
        else *loss = total;
    }
    free(a); free(d); free(delta);
    return status;
}

vmar_status vmar_mlp_internal_gradient(const vmar_mlp_model *m,
                                       const double *theta,
                                       const double *x, const double *target,
                                       size_t samples, double *loss,
                                       double *gradient) {
    return compute(m, theta, x, target, samples, loss, gradient);
}

vmar_status vmar_mlp_loss_gradient(const vmar_mlp_model *m, const double *x,
                                   const double *target, size_t samples,
                                   double *loss, double *gradient) {
    return compute(m, m ? m->theta : NULL, x, target, samples, loss, gradient);
}

typedef struct mlp_field_context {
    const vmar_mlp_model *model;
    const double *x, *target;
    size_t samples;
    double eta;
} mlp_field_context;

static vmar_status gradient_field(double time, const double *theta,
                                  size_t dim, double *out, void *ctx) {
    (void)time;
    mlp_field_context *p = ctx;
    if (dim != p->model->parameters) return VMAR_ERR_DIMENSION;
    double loss;
    vmar_status status = compute(p->model, theta, p->x, p->target,
                                 p->samples, &loss, out);
    if (status == VMAR_OK) for (size_t i = 0; i < dim; ++i) out[i] *= -p->eta;
    return status;
}

vmar_status vmar_mlp_step(vmar_mlp_model *m, const double *x,
                           const double *target, size_t samples,
                           vmar_integrator method, double time,
                           double step, double eta) {
    if (!m || !samples || !isfinite(eta) || eta <= 0) return VMAR_ERR_ARGUMENT;
    size_t required;
    vmar_status status = vmar_workspace_required(method, m->parameters, &required);
    if (status != VMAR_OK) return status;
    double *workspace = malloc(required * sizeof(double));
    double *next = malloc(m->parameters * sizeof(double));
    if (!workspace || !next) { free(workspace); free(next); return VMAR_ERR_WORKSPACE; }
    mlp_field_context context = {m, x, target, samples, eta};
    status = vmar_step(method, time, step, gradient_field, &context,
                       m->theta, m->parameters, workspace, required, next);
    if (status == VMAR_OK) memcpy(m->theta, next, m->parameters * sizeof(double));
    free(workspace); free(next);
    return status;
}
