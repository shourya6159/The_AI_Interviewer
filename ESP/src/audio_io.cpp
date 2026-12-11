#include "audio_io.h"

#include <driver/i2s.h>
#include <esp_heap_caps.h>
#include <freertos/stream_buffer.h>

#include "config.h"

namespace audio {

static const i2s_port_t MIC_PORT = I2S_NUM_0;
static const i2s_port_t SPK_PORT = I2S_NUM_1;
static const size_t MIC_FRAMES = 512;

static StreamBufferHandle_t s_stt = nullptr;   // int16 bytes for Deepgram
static StreamBufferHandle_t s_cnn = nullptr;   // float samples for the filler CNN
static StaticStreamBuffer_t s_stt_ctrl, s_cnn_ctrl;
static volatile bool s_stt_on = false;
static volatile bool s_cnn_on = false;
static volatile float s_rms = 0.0f;

static StreamBufferHandle_t makeBuffer(size_t bytes, StaticStreamBuffer_t *ctrl) {
    uint8_t *storage = (uint8_t *)heap_caps_malloc(bytes + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!storage) storage = (uint8_t *)malloc(bytes + 1);
    if (!storage) return nullptr;
    return xStreamBufferCreateStatic(bytes, 1, storage, ctrl);
}

static bool beginMic() {
    i2s_config_t cfg = {};
    cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
    cfg.sample_rate = MIC_SAMPLE_RATE;
    cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;
    cfg.channel_format = MIC_USE_RIGHT_CHANNEL ? I2S_CHANNEL_FMT_ONLY_RIGHT : I2S_CHANNEL_FMT_ONLY_LEFT;
    cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
    cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
    cfg.dma_buf_count = 8;
    cfg.dma_buf_len = MIC_FRAMES;
    cfg.use_apll = false;
    if (i2s_driver_install(MIC_PORT, &cfg, 0, nullptr) != ESP_OK) return false;
    i2s_pin_config_t pins = {};
    pins.mck_io_num = I2S_PIN_NO_CHANGE;
    pins.bck_io_num = MIC_PIN_SCK;
    pins.ws_io_num = MIC_PIN_WS;
    pins.data_out_num = I2S_PIN_NO_CHANGE;
    pins.data_in_num = MIC_PIN_SD;
    if (i2s_set_pin(MIC_PORT, &pins) != ESP_OK) return false;
    i2s_zero_dma_buffer(MIC_PORT);
    return true;
}

static bool beginSpeaker() {
    i2s_config_t cfg = {};
    cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX);
    cfg.sample_rate = TTS_SAMPLE_RATE;
    cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
    cfg.channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT;
    cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
    cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
    cfg.dma_buf_count = 8;
    cfg.dma_buf_len = 512;
    cfg.use_apll = false;
    cfg.tx_desc_auto_clear = true;  // silence instead of a buzzing loop when the buffer runs dry
    if (i2s_driver_install(SPK_PORT, &cfg, 0, nullptr) != ESP_OK) return false;
    i2s_pin_config_t pins = {};
    pins.mck_io_num = I2S_PIN_NO_CHANGE;
    pins.bck_io_num = SPK_PIN_BCLK;
    pins.ws_io_num = SPK_PIN_LRC;
    pins.data_out_num = SPK_PIN_DIN;
    pins.data_in_num = I2S_PIN_NO_CHANGE;
    if (i2s_set_pin(SPK_PORT, &pins) != ESP_OK) return false;
    i2s_zero_dma_buffer(SPK_PORT);
    return true;
}

// Reads the microphone forever: 32-bit I2S words -> float [-1,1] with gain and DC removal.
static void micTask(void *) {
    static int32_t raw[MIC_FRAMES];
    static float samples[MIC_FRAMES];
    static int16_t pcm[MIC_FRAMES];
    float x_prev = 0.0f, y_prev = 0.0f;
    double energy = 0.0;
    size_t energy_n = 0;

    for (;;) {
        size_t bytes = 0;
        if (i2s_read(MIC_PORT, raw, sizeof(raw), &bytes, portMAX_DELAY) != ESP_OK || bytes == 0) continue;
        const size_t n = bytes / sizeof(int32_t);
        for (size_t i = 0; i < n; ++i) {
            // INMP441: 24-bit sample, left-justified in the 32-bit slot.
            const float x = (float)(raw[i] >> 8) / 8388608.0f * MIC_GAIN;
            const float y = x - x_prev + 0.995f * y_prev;  // DC blocker
            x_prev = x;
            y_prev = y;
            const float c = y > 1.0f ? 1.0f : (y < -1.0f ? -1.0f : y);
            samples[i] = c;
            pcm[i] = (int16_t)(c * 32767.0f);
            energy += (double)c * c;
        }
        energy_n += n;
        if (energy_n >= MIC_SAMPLE_RATE / 4) {
            s_rms = sqrtf((float)(energy / energy_n));
            energy = 0.0;
            energy_n = 0;
        }
        // Never block the reader: if a consumer falls behind, drop this block for it.
        if (s_stt_on) xStreamBufferSend(s_stt, pcm, n * sizeof(int16_t), 0);
        if (s_cnn_on) xStreamBufferSend(s_cnn, samples, n * sizeof(float), 0);
    }
}

bool begin() {
    s_stt = makeBuffer(MIC_SAMPLE_RATE * sizeof(int16_t) * 2, &s_stt_ctrl);  // 2 s
    s_cnn = makeBuffer(MIC_SAMPLE_RATE * sizeof(float) * 2, &s_cnn_ctrl);    // 2 s
    if (!s_stt || !s_cnn) return false;
    if (!beginMic() || !beginSpeaker()) return false;
    return xTaskCreatePinnedToCore(micTask, "mic", 4096, nullptr, 5, nullptr, 0) == pdPASS;
}

void enableStt(bool on) {
    if (on) xStreamBufferReset(s_stt);
    s_stt_on = on;
}

void enableCnn(bool on) {
    if (on) xStreamBufferReset(s_cnn);
    s_cnn_on = on;
}

size_t sttAvailable() { return xStreamBufferBytesAvailable(s_stt); }

size_t readStt(uint8_t *dst, size_t max_bytes) {
    return xStreamBufferReceive(s_stt, dst, max_bytes & ~(size_t)1, 0);
}

size_t readCnn(float *dst, size_t n, uint32_t timeout_ms) {
    size_t got = 0;
    const uint32_t start = millis();
    while (got < n) {
        const uint32_t waited = millis() - start;
        if (waited >= timeout_ms) break;
        got += xStreamBufferReceive(s_cnn, (uint8_t *)(dst + got), (n - got) * sizeof(float),
                                    pdMS_TO_TICKS(timeout_ms - waited)) / sizeof(float);
    }
    return got;
}

void playPcm16(const int16_t *samples, size_t count) {
    static int16_t stereo[512];
    size_t i = 0;
    while (i < count) {
        size_t n = 0;
        for (; n < 256 && i < count; ++n, ++i) {
            const int16_t v = (int16_t)(samples[i] * SPK_VOLUME);
            stereo[2 * n] = v;
            stereo[2 * n + 1] = v;
        }
        size_t written = 0;
        i2s_write(SPK_PORT, stereo, n * 2 * sizeof(int16_t), &written, portMAX_DELAY);
    }
}

void playSilence(uint32_t ms) {
    static const int16_t zeros[256] = {0};
    size_t frames = (size_t)TTS_SAMPLE_RATE * ms / 1000;
    while (frames) {
        const size_t n = frames < 256 ? frames : 256;
        playPcm16(zeros, n);
        frames -= n;
    }
}

void speakerFlush() {
    // Push enough silence through the DMA ring that the last words are actually heard.
    playSilence(250);
}

float lastRms() { return s_rms; }

}  // namespace audio
