#include "audio_cnn.h"

#include <math.h>
#include <string.h>

#include "nn_common.h"
#include "../model_data/model_data.h"

#define N_FFT ACNN_N_FFT
#define N_BINS (N_FFT / 2 + 1)
#define IMG 64

static float *s_window = NULL;     /* periodic Hann, N_FFT */
static float *s_cos = NULL;        /* FFT twiddles, N_FFT/2 */
static float *s_sin = NULL;
static float *s_re = NULL, *s_im = NULL;
static float *s_power = NULL;      /* N_BINS */
static float *s_mel = NULL;        /* N_MELS x FRAMES (dB) */
static float *s_a = NULL, *s_b = NULL;  /* CNN activations, HIDDEN x 64 x 64 each */

int acnn_init(void) {
    if (s_window) return 0;
    s_window = (float *)nn_alloc(sizeof(float) * N_FFT);
    s_cos = (float *)nn_alloc(sizeof(float) * N_FFT / 2);
    s_sin = (float *)nn_alloc(sizeof(float) * N_FFT / 2);
    s_re = (float *)nn_alloc(sizeof(float) * N_FFT);
    s_im = (float *)nn_alloc(sizeof(float) * N_FFT);
    s_power = (float *)nn_alloc(sizeof(float) * N_BINS);
    s_mel = (float *)nn_alloc(sizeof(float) * ACNN_N_MELS * ACNN_FRAMES);
    s_a = (float *)nn_alloc(sizeof(float) * ACNN_HIDDEN * IMG * IMG);
    s_b = (float *)nn_alloc(sizeof(float) * ACNN_HIDDEN * IMG * IMG);
    if (!s_window || !s_cos || !s_sin || !s_re || !s_im || !s_power || !s_mel || !s_a || !s_b) {
        acnn_free();
        return -1;
    }
    for (int n = 0; n < N_FFT; ++n)
        s_window[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * n / N_FFT));
    for (int k = 0; k < N_FFT / 2; ++k) {
        s_cos[k] = (float)cos(2.0 * M_PI * k / N_FFT);
        s_sin[k] = (float)-sin(2.0 * M_PI * k / N_FFT);
    }
    return 0;
}

void acnn_free(void) {
    nn_free(s_window); nn_free(s_cos); nn_free(s_sin); nn_free(s_re); nn_free(s_im);
    nn_free(s_power); nn_free(s_mel); nn_free(s_a); nn_free(s_b);
    s_window = s_cos = s_sin = s_re = s_im = s_power = s_mel = s_a = s_b = NULL;
}

const char *acnn_class_name(int index) {
    return (index >= 0 && index < ACNN_NUM_CLASSES) ? acnn_classes[index] : "unknown";
}

float acnn_rms(const float *audio, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double)audio[i] * audio[i];
    return (float)sqrt(s / n);
}

/* In-place iterative radix-2 FFT of length N_FFT. */
static void fft(float *re, float *im) {
    for (int i = 1, j = 0; i < N_FFT; ++i) {
        int bit = N_FFT >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= N_FFT; len <<= 1) {
        const int half = len >> 1, step = N_FFT / len;
        for (int i = 0; i < N_FFT; i += len) {
            for (int k = 0; k < half; ++k) {
                const float wr = s_cos[k * step], wi = s_sin[k * step];
                const int a = i + k, b = a + half;
                const float xr = re[b] * wr - im[b] * wi;
                const float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
}

void acnn_spectrogram_image(const float *audio, float *img) {
    if (!s_window && acnn_init() != 0) return;
    const int pad = N_FFT / 2;  /* librosa center=True, pad_mode='constant' */

    for (int t = 0; t < ACNN_FRAMES; ++t) {
        const int start = t * ACNN_HOP - pad;
        for (int n = 0; n < N_FFT; ++n) {
            const int idx = start + n;
            const float x = (idx >= 0 && idx < ACNN_SR) ? audio[idx] : 0.0f;
            s_re[n] = x * s_window[n];
            s_im[n] = 0.0f;
        }
        fft(s_re, s_im);
        for (int k = 0; k < N_BINS; ++k) s_power[k] = s_re[k] * s_re[k] + s_im[k] * s_im[k];
        for (int m = 0; m < ACNN_N_MELS; ++m) {
            const float *w = acnn_mel_weights + acnn_mel_offset[m];
            const float *p = s_power + acnn_mel_start[m];
            float s = 0.0f;
            for (int i = 0; i < acnn_mel_len[m]; ++i) s += w[i] * p[i];
            s_mel[m * ACNN_FRAMES + t] = s;
        }
    }

    /* power_to_db(ref=1.0, amin=1e-10, top_db=80) */
    const int total = ACNN_N_MELS * ACNN_FRAMES;
    float vmax = -INFINITY;
    for (int i = 0; i < total; ++i) {
        const float v = s_mel[i] > 1e-10f ? s_mel[i] : 1e-10f;
        s_mel[i] = 10.0f * log10f(v);
        if (s_mel[i] > vmax) vmax = s_mel[i];
    }
    float vmin = INFINITY;
    for (int i = 0; i < total; ++i) {
        if (s_mel[i] < vmax - 80.0f) s_mel[i] = vmax - 80.0f;
        if (s_mel[i] < vmin) vmin = s_mel[i];
    }

    /* imshow(cmap='gray', origin='lower') auto-scales to [vmin, vmax], 256-entry colour map. */
    const float range = vmax - vmin;
    for (int r = 0; r < IMG; ++r) {
        const int m = IMG - 1 - r;  /* origin='lower': low frequencies at the bottom */
        for (int c = 0; c < IMG; ++c) {
            const int t = c < ACNN_FRAMES ? c : ACNN_FRAMES - 1;
            float norm = range > 0 ? (s_mel[m * ACNN_FRAMES + t] - vmin) / range : 0.0f;
            int idx = (int)(norm * 256.0f);
            if (idx < 0) idx = 0;
            if (idx > 255) idx = 255;
            img[r * IMG + c] = acnn_gray_lut[idx] / 255.0f;
        }
    }
}

int acnn_predict(const float *img, float probs[4]) {
    if (!s_a && acnn_init() != 0) return -1;
    const int H = ACNN_HIDDEN;
    nn_conv3x3(img, 1, 64, 64, acnn_conv0_w, acnn_conv0_b, H, 1, s_a, 1);
    nn_conv3x3(s_a, H, 64, 64, acnn_conv1_w, acnn_conv1_b, H, 1, s_b, 1);
    nn_maxpool2(s_b, H, 64, 64, s_a);                       /* H x 32 x 32 */
    nn_conv3x3(s_a, H, 32, 32, acnn_conv2_w, acnn_conv2_b, H, 1, s_b, 1);
    nn_conv3x3(s_b, H, 32, 32, acnn_conv3_w, acnn_conv3_b, H, 1, s_a, 1);
    nn_maxpool2(s_a, H, 32, 32, s_b);                       /* H x 16 x 16, flattened C,H,W */
    const int nin = H * 16 * 16;
    for (int k = 0; k < ACNN_NUM_CLASSES; ++k) {
        float s = acnn_fc_b[k];
        const float *w = acnn_fc_w + (size_t)k * nin;
        for (int i = 0; i < nin; ++i) s += w[i] * s_b[i];
        probs[k] = s;
    }
    nn_softmax(probs, ACNN_NUM_CLASSES);
    int best = 0;
    for (int k = 1; k < ACNN_NUM_CLASSES; ++k) if (probs[k] > probs[best]) best = k;
    return best;
}
