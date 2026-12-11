#include "clothing_cnn.h"

#include <math.h>
#include <string.h>

#include "nn_common.h"
#include "../model_data/model_data.h"

static float *s_input = NULL;  /* 1 x 300 x 300 */
static float *s_buf_a = NULL;  /* ping */
static float *s_buf_b = NULL;  /* pong */

static const float *const k_w[CLOTH_NUM_LAYERS] = {cloth_conv0_w, cloth_conv1_w, cloth_conv2_w, cloth_conv3_w, cloth_conv4_w};
static const float *const k_b[CLOTH_NUM_LAYERS] = {cloth_conv0_b, cloth_conv1_b, cloth_conv2_b, cloth_conv3_b, cloth_conv4_b};

static size_t layer_out_floats(int layer) {
    int size = CLOTH_IMAGE_SIZE;
    for (int i = 0; i <= layer; ++i) size = (size - 1) / 2 + 1;
    return (size_t)cloth_channels[layer + 1] * size * size;
}

int cloth_init(void) {
    if (s_input) return 0;
    size_t a = 0, b = 0;
    for (int i = 0; i < CLOTH_NUM_LAYERS; ++i) {
        size_t n = layer_out_floats(i);
        if (i % 2 == 0) { if (n > a) a = n; } else { if (n > b) b = n; }
    }
    s_input = (float *)nn_alloc(sizeof(float) * CLOTH_IMAGE_SIZE * CLOTH_IMAGE_SIZE);
    s_buf_a = (float *)nn_alloc(sizeof(float) * a);
    s_buf_b = (float *)nn_alloc(sizeof(float) * b);
    if (!s_input || !s_buf_a || !s_buf_b) { cloth_free(); return -1; }
    return 0;
}

void cloth_free(void) {
    nn_free(s_input); nn_free(s_buf_a); nn_free(s_buf_b);
    s_input = s_buf_a = s_buf_b = NULL;
}

float *cloth_input_buffer(void) { return s_input; }

const char *cloth_class_name(int index) {
    return (index >= 0 && index < CLOTH_NUM_CLASSES) ? cloth_classes[index] : "unknown";
}

void cloth_resize_gray(const uint8_t *src, int src_w, int src_h, float *dst) {
    /* Same sampling grid as OpenCV INTER_LINEAR: src = (dst + 0.5) * scale - 0.5, edges clamped. */
    const int n = CLOTH_IMAGE_SIZE;
    const float sx = (float)src_w / n, sy = (float)src_h / n;
    for (int y = 0; y < n; ++y) {
        float fy = (y + 0.5f) * sy - 0.5f;
        if (fy < 0) fy = 0;
        int y0 = (int)fy;
        if (y0 > src_h - 1) y0 = src_h - 1;
        int y1 = y0 + 1 < src_h ? y0 + 1 : src_h - 1;
        const float wy = fy - y0;
        for (int x = 0; x < n; ++x) {
            float fx = (x + 0.5f) * sx - 0.5f;
            if (fx < 0) fx = 0;
            int x0 = (int)fx;
            if (x0 > src_w - 1) x0 = src_w - 1;
            int x1 = x0 + 1 < src_w ? x0 + 1 : src_w - 1;
            const float wx = fx - x0;
            const float top = src[y0 * src_w + x0] * (1 - wx) + src[y0 * src_w + x1] * wx;
            const float bot = src[y1 * src_w + x0] * (1 - wx) + src[y1 * src_w + x1] * wx;
            dst[y * n + x] = (top * (1 - wy) + bot * wy) / 255.0f;
        }
    }
}

int cloth_predict(const float *img300, float probs[3]) {
    if (!s_buf_a && cloth_init() != 0) return -1;
    const float *in = img300;
    int size = CLOTH_IMAGE_SIZE;
    float *out = s_buf_a;
    for (int i = 0; i < CLOTH_NUM_LAYERS; ++i) {
        out = (i % 2 == 0) ? s_buf_a : s_buf_b;
        nn_conv3x3(in, cloth_channels[i], size, size, k_w[i], k_b[i], cloth_channels[i + 1], 2, out, 1);
        size = (size - 1) / 2 + 1;
        in = out;
    }
    /* global average pool + linear */
    const int c = cloth_channels[CLOTH_NUM_LAYERS];
    float pooled[64];
    for (int ch = 0; ch < c && ch < 64; ++ch) {
        double s = 0;
        const float *p = in + (size_t)ch * size * size;
        for (int i = 0; i < size * size; ++i) s += p[i];
        pooled[ch] = (float)(s / (size * size));
    }
    for (int k = 0; k < CLOTH_NUM_CLASSES; ++k) {
        float s = cloth_fc_b[k];
        for (int ch = 0; ch < c; ++ch) s += cloth_fc_w[k * c + ch] * pooled[ch];
        probs[k] = s;
    }
    nn_softmax(probs, CLOTH_NUM_CLASSES);
    int best = 0;
    for (int k = 1; k < CLOTH_NUM_CLASSES; ++k) if (probs[k] > probs[best]) best = k;
    return best;
}
