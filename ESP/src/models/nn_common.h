/* Small helpers shared by the on-device models. Plain C: builds for the ESP32-S3
 * and with gcc on a laptop (ESP/tools/host_test) so results can be checked against PyTorch. */
#pragma once

#include <stddef.h>
#include <stdlib.h>

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
/* Large buffers go to the 8 MB PSRAM; fall back to internal RAM if PSRAM is missing. */
static inline void *nn_alloc(size_t bytes) {
    void *p = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    return p ? p : malloc(bytes);
}
#else
static inline void *nn_alloc(size_t bytes) { return malloc(bytes); }
#endif

static inline void nn_free(void *p) { free(p); }

/* 3x3 convolution, padding 1, given stride, optional ReLU.
 * in: [cin][h][w], weights: [cout][cin][3][3], out: [cout][ho][wo] with ho = (h - 1) / stride + 1. */
void nn_conv3x3(const float *in, int cin, int h, int w,
                const float *weights, const float *bias, int cout, int stride,
                float *out, int relu);

/* 2x2 max pooling, stride 2 (floor). in: [c][h][w] -> out: [c][h/2][w/2]. */
void nn_maxpool2(const float *in, int c, int h, int w, float *out);

/* Numerically stable softmax in place. */
void nn_softmax(float *x, int n);
