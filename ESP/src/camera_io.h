// OV3660 camera -> 8-bit grayscale frames for the clothing CNN.
#pragma once

#include <Arduino.h>

namespace camera {

bool begin();

// Capture one frame and convert it to grayscale (cv2 BGR2GRAY weights) into dst (w*h bytes).
// dst must hold 640*480 bytes. Returns false if no frame was captured.
bool captureGray(uint8_t *dst, int *w, int *h);

}  // namespace camera
