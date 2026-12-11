/* Transcript correction for the small LLM: a C port of correct_text() in
 * Preprocessor/STT/deepgram_mic_vocab_test.py (name introductions + fuzzy vocabulary fix). */
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Correct `in` into `out`.
 * low_words: lowercase words Deepgram reported with confidence below TF_LOW_CONFIDENCE; only those
 *            are fuzzy-corrected. Pass NULL to fuzzy-correct every out-of-vocabulary word.
 * Returns the number of corrections made (names + words). */
int tf_correct(const char *in, const char *const *low_words, int n_low, char *out, size_t out_size);

/* Keyterms for Deepgram's keyterm prompting (names and technical terms). */
int tf_keyterm_count(void);
const char *tf_keyterm(int index);

#ifdef __cplusplus
}
#endif
