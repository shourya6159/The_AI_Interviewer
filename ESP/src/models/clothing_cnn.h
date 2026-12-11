/* Clothing classifier (Cloth-Detector/clothing_best_300_gray.pth): shirt / suit / tshirt. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Allocate work buffers (about 2 MB, PSRAM on the ESP32). Returns 0 on success. */
int cloth_init(void);
void cloth_free(void);

/* Resize an 8-bit grayscale frame to 300x300 like cv2.resize(INTER_LINEAR) and scale to [0,1].
 * dst must hold 300*300 floats. */
void cloth_resize_gray(const uint8_t *src, int src_w, int src_h, float *dst);

/* Run the CNN on a 300x300 image in [0,1]. Writes softmax probabilities, returns the best class. */
int cloth_predict(const float *img300, float probs[3]);

/* Input buffer owned by the model (300*300 floats) - fill it with cloth_resize_gray. */
float *cloth_input_buffer(void);

const char *cloth_class_name(int index);

#ifdef __cplusplus
}
#endif
