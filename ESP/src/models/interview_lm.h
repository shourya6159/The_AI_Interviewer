/* Interview-question LM (LLM/train_interviewer.py, architecture v2 with sentence memory).
 * A C port of InterviewLM.forward + run_generate(beam=5, length_penalty=0.6, temperature=0). */
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dequantise the 2/4-bit weights into float buffers (~1.8 MB, PSRAM). Returns 0 on success. */
int lm_init(void);
void lm_free(void);

/* Question 1: q1 and a1 NULL (or empty). Question 2: give intro, q1 and a1.
 * Writes the question (with casing, ends in '?') into out. Returns its length, or -1 on error. */
int lm_generate(const char *intro, const char *q1, const char *a1, char *out, size_t out_size);

#ifdef __cplusplus
}
#endif
