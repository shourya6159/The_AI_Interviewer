#include "nn_common.h"

#include <math.h>
#include <string.h>

void nn_conv3x3(const float *in, int cin, int h, int w,
                const float *weights, const float *bias, int cout, int stride,
                float *out, int relu) {
    const int ho = (h - 1) / stride + 1;
    const int wo = (w - 1) / stride + 1;
    const int plane = ho * wo;

    for (int co = 0; co < cout; ++co) {
        float *o = out + (size_t)co * plane;
        const float b = bias ? bias[co] : 0.0f;
        for (int i = 0; i < plane; ++i) o[i] = b;

        for (int ci = 0; ci < cin; ++ci) {
            const float *src = in + (size_t)ci * h * w;
            const float *k = weights + ((size_t)co * cin + ci) * 9;
            for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                    const float wt = k[ky * 3 + kx];
                    /* valid output columns: 0 <= ox*stride + kx - 1 < w */
                    int ox0 = 0;
                    while (ox0 * stride + kx - 1 < 0) ++ox0;
                    int ox1 = wo;
                    while (ox1 > ox0 && (ox1 - 1) * stride + kx - 1 >= w) --ox1;
                    for (int oy = 0; oy < ho; ++oy) {
                        const int iy = oy * stride + ky - 1;
                        if (iy < 0 || iy >= h) continue;
                        const float *row = src + (size_t)iy * w + kx - 1;
                        float *orow = o + (size_t)oy * wo;
                        if (stride == 1) {
                            for (int ox = ox0; ox < ox1; ++ox) orow[ox] += wt * row[ox];
                        } else {
                            for (int ox = ox0; ox < ox1; ++ox) orow[ox] += wt * row[ox * stride];
                        }
                    }
                }
            }
        }
        if (relu) {
            for (int i = 0; i < plane; ++i) if (o[i] < 0.0f) o[i] = 0.0f;
        }
    }
}

void nn_maxpool2(const float *in, int c, int h, int w, float *out) {
    const int ho = h / 2, wo = w / 2;
    for (int ch = 0; ch < c; ++ch) {
        const float *src = in + (size_t)ch * h * w;
        float *dst = out + (size_t)ch * ho * wo;
        for (int y = 0; y < ho; ++y) {
            const float *r0 = src + (size_t)(2 * y) * w;
            const float *r1 = r0 + w;
            for (int x = 0; x < wo; ++x) {
                float m = r0[2 * x];
                if (r0[2 * x + 1] > m) m = r0[2 * x + 1];
                if (r1[2 * x] > m) m = r1[2 * x];
                if (r1[2 * x + 1] > m) m = r1[2 * x + 1];
                dst[y * wo + x] = m;
            }
        }
    }
}

void nn_softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > m) m = x[i];
    float s = 0.0f;
    for (int i = 0; i < n; ++i) { x[i] = expf(x[i] - m); s += x[i]; }
    for (int i = 0; i < n; ++i) x[i] /= s;
}
