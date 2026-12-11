// Background "like" / "umm" counter: the sliding-window loop of stream_audio_fast.py run_stream().
#pragma once

#include <Arduino.h>

namespace filler {

bool begin();

// Start a fresh count. count_events=false (introduction): detections are printed but not counted.
void start(bool count_events);
void stop();

int likes();
int umms();

}  // namespace filler
