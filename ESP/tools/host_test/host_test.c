/* Laptop harness for the firmware's model code (ESP/src/models). Built and driven by verify.py.
 *
 *   host_test cloth FILE           FILE: 300*300 float32 image in [0,1]   -> 3 probabilities
 *   host_test clothraw FILE W H    FILE: W*H uint8 grayscale frame          -> 3 probabilities
 *   host_test audio FILE           FILE: 22050 float32 samples; writes FILE.img (64*64 float32) -> 4 probabilities
 *   host_test lm   < lines "intro<TAB>q1<TAB>a1"                            -> one question per line
 *   host_test fix  < lines "text<TAB>low words separated by spaces, or -"   -> corrected text per line
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/models/audio_cnn.h"
#include "../../src/models/clothing_cnn.h"
#include "../../src/models/interview_lm.h"
#include "../../src/models/text_fix.h"

static void *read_file(const char *path, size_t expect) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    void *buf = malloc(expect);
    if (fread(buf, 1, expect, f) != expect) { fprintf(stderr, "%s: short read\n", path); exit(1); }
    fclose(f);
    return buf;
}

static char *field(char **cursor) {
    char *start = *cursor;
    if (!start) return NULL;
    char *tab = strchr(start, '\t');
    if (tab) { *tab = 0; *cursor = tab + 1; } else { *cursor = NULL; }
    return start;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: host_test cloth|clothraw|audio|lm|fix ...\n"); return 2; }
    const char *cmd = argv[1];

    if (!strcmp(cmd, "cloth") || !strcmp(cmd, "clothraw")) {
        if (cloth_init()) return 1;
        float *img = cloth_input_buffer();
        if (!strcmp(cmd, "cloth")) {
            float *src = (float *)read_file(argv[2], sizeof(float) * 300 * 300);
            memcpy(img, src, sizeof(float) * 300 * 300);
            free(src);
        } else {
            const int w = atoi(argv[3]), h = atoi(argv[4]);
            uint8_t *src = (uint8_t *)read_file(argv[2], (size_t)w * h);
            cloth_resize_gray(src, w, h, img);
            free(src);
        }
        float p[3];
        cloth_predict(img, p);
        printf("%.7f %.7f %.7f\n", p[0], p[1], p[2]);
        return 0;
    }

    if (!strcmp(cmd, "audio")) {
        if (acnn_init()) return 1;
        float *audio = (float *)read_file(argv[2], sizeof(float) * ACNN_WINDOW_SAMPLES);
        float img[64 * 64], p[4];
        acnn_spectrogram_image(audio, img);
        char path[512];
        snprintf(path, sizeof(path), "%s.img", argv[2]);
        FILE *f = fopen(path, "wb");
        fwrite(img, sizeof(float), 64 * 64, f);
        fclose(f);
        acnn_predict(img, p);
        printf("%.7f %.7f %.7f %.7f\n", p[0], p[1], p[2], p[3]);
        free(audio);
        return 0;
    }

    static char line[8192], out[4096];
    if (!strcmp(cmd, "lm")) {
        if (lm_init()) return 1;
        while (fgets(line, sizeof(line), stdin)) {
            line[strcspn(line, "\n")] = 0;
            char *cur = line;
            char *intro = field(&cur), *q1 = field(&cur), *a1 = field(&cur);
            lm_generate(intro, q1, a1, out, sizeof(out));
            printf("%s\n", out);
            fflush(stdout);
        }
        return 0;
    }

    if (!strcmp(cmd, "fix")) {
        while (fgets(line, sizeof(line), stdin)) {
            line[strcspn(line, "\n")] = 0;
            char *cur = line;
            char *text = field(&cur), *lows = field(&cur);
            const char *words[256];
            int n = 0;
            int all = !lows || !strcmp(lows, "-");
            if (!all) {
                for (char *tok = strtok(lows, " "); tok && n < 256; tok = strtok(NULL, " ")) words[n++] = tok;
            }
            tf_correct(text, all ? NULL : words, n, out, sizeof(out));
            printf("%s\n", out);
        }
        return 0;
    }

    fprintf(stderr, "unknown command %s\n", cmd);
    return 2;
}
