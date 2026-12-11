// I2S microphone (INMP441) and speaker (MAX98357A).
#pragma once

#include <Arduino.h>

namespace audio {

// Start the microphone reader task and the speaker driver. Returns false on failure.
bool begin();

// Route microphone audio to the Deepgram stream (int16 at MIC_SAMPLE_RATE) and/or the filler CNN.
void enableStt(bool on);
void enableCnn(bool on);

// Bytes of int16 microphone audio waiting for Deepgram.
size_t sttAvailable();

// Read up to max_bytes of int16 microphone audio queued for Deepgram (non-blocking).
size_t readStt(uint8_t *dst, size_t max_bytes);

// Read exactly n float samples queued for the CNN; waits up to timeout_ms. Returns samples read.
size_t readCnn(float *dst, size_t n, uint32_t timeout_ms);

// Speaker: play 16-bit mono PCM at TTS_SAMPLE_RATE (blocking until queued to DMA).
void playPcm16(const int16_t *samples, size_t count);
void playSilence(uint32_t ms);
void speakerFlush();

// Average microphone RMS (after gain) over the last ~0.25 s, for the "mic" level meter.
float lastRms();

}  // namespace audio
