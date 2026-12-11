// Deepgram Nova-3 live speech-to-text (WebSocket) and Aura text-to-speech (HTTPS) for the ESP32-S3.
#pragma once

#include <Arduino.h>

namespace deepgram {

struct Heard {
    String raw;        // Deepgram transcript
    String processed;  // after name / vocabulary correction for the small LLM
    int likes = 0;     // filler words counted by the Audio CNN during this turn
    int umms = 0;
};

// One hearing turn: microphone -> Deepgram until TF_TURN_END_SILENCE_MS of silence or STT_MAX_TURN_MS.
// The filler CNN runs alongside (count_fillers=false: printed but not counted).
// Returns false if nothing was recognised (timeout / connection error).
bool listenTurn(const char *turn_name, bool count_fillers, Heard &out);

// Speak text through the MAX98357A. cache=true keeps the audio in flash (fixed prompts).
bool speak(const char *text, bool cache);

}  // namespace deepgram
