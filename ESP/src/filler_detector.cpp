#include "filler_detector.h"

#include <esp_heap_caps.h>

#include "audio_io.h"
#include "models/audio_cnn.h"

namespace filler {

static volatile bool s_active = false;
static volatile bool s_count = true;
static volatile int s_likes = 0;
static volatile int s_umms = 0;
static volatile uint32_t s_generation = 0;

static void task(void *) {
    float *window = (float *)heap_caps_malloc(sizeof(float) * ACNN_WINDOW_SAMPLES, MALLOC_CAP_SPIRAM);
    float *image = (float *)heap_caps_malloc(sizeof(float) * 64 * 64, MALLOC_CAP_SPIRAM);
    static float chunk[ACNN_STEP_SAMPLES];
    uint32_t generation = 0;
    int cooldown = 0;

    for (;;) {
        if (!s_active) {
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        if (generation != s_generation) {  // new hearing turn: start from silence, like run_stream
            generation = s_generation;
            memset(window, 0, sizeof(float) * ACNN_WINDOW_SAMPLES);
            cooldown = 0;
        }
        // 1. next 0.25 s
        if (audio::readCnn(chunk, ACNN_STEP_SAMPLES, 500) < ACNN_STEP_SAMPLES) continue;
        // 2. slide the 1 s window
        memmove(window, window + ACNN_STEP_SAMPLES, sizeof(float) * (ACNN_WINDOW_SAMPLES - ACNN_STEP_SAMPLES));
        memcpy(window + ACNN_WINDOW_SAMPLES - ACNN_STEP_SAMPLES, chunk, sizeof(chunk));
        // cooldown after a detection
        if (cooldown > 0) { --cooldown; continue; }
        // 3. noise gate
        if (acnn_rms(window, ACNN_WINDOW_SAMPLES) < ACNN_VOLUME_THRESHOLD) continue;
        // 4. spectrogram image + CNN
        float probs[4];
        acnn_spectrogram_image(window, image);
        const int label = acnn_predict(image, probs);
        if (probs[label] < ACNN_CONFIDENCE_THRESHOLD) continue;
        if (label != ACNN_LIKE && label != ACNN_UMM) continue;
        if (!s_active || generation != s_generation) continue;

        Serial.printf("\n[Audio CNN] %s detected (%.1f%%)\n", label == ACNN_LIKE ? "LIKE" : "UMM", probs[label] * 100);
        if (s_count) {
            if (label == ACNN_LIKE) ++s_likes; else ++s_umms;
            Serial.printf("[Audio CNN] counted | Likes=%d Umm=%d\n", s_likes, s_umms);
        } else {
            Serial.println("[Audio CNN] (introduction; not counted toward A1-A3)");
        }
        cooldown = ACNN_COOLDOWN_STEPS;
    }
}

bool begin() {
    if (acnn_init() != 0) return false;
    // Core 1 (Wi-Fi runs on core 0). One inference takes well under the 0.25 s step.
    return xTaskCreatePinnedToCore(task, "fillercnn", 8192, nullptr, 3, nullptr, 1) == pdPASS;
}

void start(bool count_events) {
    s_likes = 0;
    s_umms = 0;
    s_count = count_events;
    ++s_generation;
    audio::enableCnn(true);
    s_active = true;
}

void stop() {
    s_active = false;
    audio::enableCnn(false);
}

int likes() { return s_likes; }
int umms() { return s_umms; }

}  // namespace filler
