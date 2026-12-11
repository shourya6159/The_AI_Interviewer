/* Filler-word detector ("The Audio CNN/stream_audio_fast.py"): 1 s of 22050 Hz audio ->
 * 64x64 mel-spectrogram image -> garbage / like / nothing / umm. */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#define ACNN_WINDOW_SAMPLES 22050      /* 1.0 s at 22050 Hz */
#define ACNN_STEP_SAMPLES 5512         /* 0.25 s step: int(22050 * 0.25) */
#define ACNN_VOLUME_THRESHOLD 0.005f   /* RMS noise gate */
#define ACNN_CONFIDENCE_THRESHOLD 0.6f
#define ACNN_COOLDOWN_STEPS 4          /* 1 s of blindness after a detection */

enum { ACNN_GARBAGE = 0, ACNN_LIKE = 1, ACNN_NOTHING = 2, ACNN_UMM = 3 };

int acnn_init(void);
void acnn_free(void);

/* librosa melspectrogram + power_to_db + matplotlib 'gray' imshow, as the PNG the
 * PyTorch model was trained on. audio: 22050 floats in [-1,1]; img: 64*64 floats in [0,1]. */
void acnn_spectrogram_image(const float *audio, float *img);

/* Run the CNN on a 64x64 image. Writes softmax probabilities, returns the best class. */
int acnn_predict(const float *img, float probs[4]);

float acnn_rms(const float *audio, int n);
const char *acnn_class_name(int index);

#ifdef __cplusplus
}
#endif
