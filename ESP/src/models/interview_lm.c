#include "interview_lm.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "nn_common.h"
#include "../model_data/model_data.h"

#define V LM_VOCAB
#define D LM_DIM
#define HID LM_HIDDEN
#define NW (LM_NGRAM - 1)          /* words in the n-gram window */
#define L LM_CTX_LEN
#define CTX (3 * L)
#define QIN ((NW + 2) * D)          /* [window, stage, memory] */
#define XIN ((LM_NGRAM + 6) * D)    /* [window, pooled x3, stage, attended, memory, position] */
#define BEAM 5
#define LENGTH_PENALTY 0.6f
#define MIN_LEN 4
#define MAX_DONE 1024

enum { PAD = 0, UNK = 1, BOS = 2, EOS = 3 };

static float *E, *SEG, *STAGE, *POS, *WQ, *FC1, *FC2;
static int s_qmark = -1;

static float *dequant(const uint8_t *codes, const float *scales, int bits, size_t n) {
    float *w = (float *)nn_alloc(sizeof(float) * n);
    if (!w) return NULL;
    const int half = 1 << (bits - 1);
    for (size_t i = 0; i < n; ++i) {
        int code;
        if (bits == 4) code = (codes[i >> 1] >> ((i & 1) * 4)) & 0xF;
        else code = (codes[i >> 2] >> ((i & 3) * 2)) & 0x3;
        /* same float32 arithmetic as fake_quant: (floor(w/s) + 0.5) * s */
        w[i] = ((float)(code - half) + 0.5f) * scales[i / 32];
    }
    return w;
}

static int vocab_lookup(const char *word) {
    int lo = 0, hi = V - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        const int id = lm_vocab_sorted[mid];
        const int c = strcmp(lm_vocab[id], word);
        if (c == 0) return id;
        if (c < 0) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

int lm_init(void) {
    if (E) return 0;
    E = dequant(lm_emb_codes, lm_emb_scales, LM_EMB_BITS, (size_t)V * D);
    SEG = dequant(lm_seg_codes, lm_seg_scales, LM_EMB_BITS, 3 * D);
    STAGE = dequant(lm_stage_codes, lm_stage_scales, LM_EMB_BITS, 2 * D);
    POS = dequant(lm_pos_codes, lm_pos_scales, LM_EMB_BITS, (size_t)LM_MAX_Q * D);
    WQ = dequant(lm_wq_codes, lm_wq_scales, LM_EMB_BITS, (size_t)D * QIN);
    FC1 = dequant(lm_fc1_codes, lm_fc1_scales, LM_FC1_BITS, (size_t)HID * XIN);
    FC2 = dequant(lm_fc2_codes, lm_fc2_scales, LM_EMB_BITS, (size_t)D * HID);
    if (!E || !SEG || !STAGE || !POS || !WQ || !FC1 || !FC2) { lm_free(); return -1; }
    s_qmark = vocab_lookup("?");
    return 0;
}

void lm_free(void) {
    nn_free(E); nn_free(SEG); nn_free(STAGE); nn_free(POS); nn_free(WQ); nn_free(FC1); nn_free(FC2);
    E = SEG = STAGE = POS = WQ = FC1 = FC2 = NULL;
}

/* ------------------------------------------------------------------ tokenizer
 * Python: TOKEN_RE = [a-z0-9]+(?:'[a-z]+)?|[.,?!] on text.lower() with U+2019 -> '.
 * Context words drop punctuation. */
static int encode_context(const char *text, int *ids) {
    int n = 0;
    for (int i = 0; i < L; ++i) ids[i] = PAD;
    if (!text) return 0;
    char low[1024];
    size_t m = 0;
    for (const unsigned char *p = (const unsigned char *)text; *p && m + 1 < sizeof(low); ++p) {
        if (p[0] == 0xE2 && p[1] == 0x80 && p[2] == 0x99) { low[m++] = '\''; p += 2; continue; }
        low[m++] = (char)tolower(*p);
    }
    low[m] = 0;
    size_t i = 0;
    while (i < m && n < L) {
        const char c = low[i];
        const int alnum = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (!alnum) { ++i; continue; }  /* punctuation and other characters are not context words */
        size_t j = i;
        while (j < m && ((low[j] >= 'a' && low[j] <= 'z') || (low[j] >= '0' && low[j] <= '9'))) ++j;
        if (j + 1 < m && low[j] == '\'' && low[j + 1] >= 'a' && low[j + 1] <= 'z') {
            ++j;
            while (j < m && low[j] >= 'a' && low[j] <= 'z') ++j;
        }
        char word[64];
        const size_t len = (j - i) < sizeof(word) - 1 ? (j - i) : sizeof(word) - 1;
        memcpy(word, low + i, len);
        word[len] = 0;
        const int id = vocab_lookup(word);
        ids[n++] = id >= 0 ? id : UNK;
        i = j;
    }
    return n;
}

/* ------------------------------------------------------------------ model */
typedef struct {
    float ce[CTX * D];      /* context word embeddings (values) */
    float keys[CTX * D];    /* + segment embedding */
    uint8_t mask[CTX];
    float pooled[3 * D];
    const float *stage;
} Context;

static void rms_norm(float *x, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const float r = 1.0f / sqrtf(s / n + 1e-6f);
    for (int i = 0; i < n; ++i) x[i] *= r;
}

static void matvec(const float *w, const float *x, int out, int in, float *y) {
    for (int o = 0; o < out; ++o) {
        const float *row = w + (size_t)o * in;
        float s = 0;
        for (int i = 0; i < in; ++i) s += row[i] * x[i];
        y[o] = s;
    }
}

static void build_context(Context *c, const char *intro, const char *q1, const char *a1, int two) {
    int ids[3][L];
    encode_context(intro, ids[0]);
    encode_context(two ? q1 : NULL, ids[1]);
    encode_context(two ? a1 : NULL, ids[2]);
    for (int s = 0; s < 3; ++s) {
        float *pool = c->pooled + s * D;
        int count = 0;
        memset(pool, 0, sizeof(float) * D);
        for (int j = 0; j < L; ++j) {
            const int k = s * L + j, id = ids[s][j];
            c->mask[k] = id != PAD;
            for (int d = 0; d < D; ++d) {
                c->ce[k * D + d] = E[(size_t)id * D + d];
                c->keys[k * D + d] = E[(size_t)id * D + d] + SEG[s * D + d];
            }
            if (c->mask[k]) {
                ++count;
                for (int d = 0; d < D; ++d) pool[d] += E[(size_t)id * D + d];
            }
        }
        const float div = sqrtf(count > 1 ? (float)count : 1.0f);
        for (int d = 0; d < D; ++d) pool[d] /= div;
    }
    c->stage = STAGE + (two ? D : 0);
}

/* Logits for the next word. win: last NW words, mem: run / sqrt(max(t,1)), t: position. */
static void forward(const Context *c, const int *win, const float *mem, int t, float *logits) {
    /* static: keeps ~7 KB off the (small) task stack on the ESP32 */
    static float qin[QIN], x[XIN], q[D], a[D], hidden[HID], h[D], ra[D];
    static float scores[CTX];

    for (int j = 0; j < NW; ++j) memcpy(qin + j * D, E + (size_t)win[j] * D, sizeof(float) * D);
    memcpy(qin + NW * D, c->stage, sizeof(float) * D);
    memcpy(qin + (NW + 1) * D, mem, sizeof(float) * D);
    memcpy(x, qin, sizeof(float) * NW * D);   /* x starts with the same window embeddings */
    rms_norm(qin, QIN);
    matvec(WQ, qin, D, QIN, q);

    /* copy attention over every context word */
    const float scale = LM_ATTN_SCALE / sqrtf((float)D);
    float mx = -INFINITY;
    for (int k = 0; k < CTX; ++k) {
        float s = 0;
        for (int d = 0; d < D; ++d) s += q[d] * c->keys[k * D + d];
        scores[k] = c->mask[k] ? s * scale : -1e9f;
        if (scores[k] > mx) mx = scores[k];
    }
    float sum = 0;
    for (int k = 0; k < CTX; ++k) { scores[k] = expf(scores[k] - mx); sum += scores[k]; }
    memset(a, 0, sizeof(a));
    for (int k = 0; k < CTX; ++k) {
        const float p = scores[k] / sum;
        if (p == 0.0f) continue;
        for (int d = 0; d < D; ++d) a[d] += p * c->ce[k * D + d];
    }

    /* x = [window, pooled, stage, attended, memory, position] */
    float *px = x + NW * D;
    memcpy(px, c->pooled, sizeof(float) * 3 * D); px += 3 * D;
    memcpy(px, c->stage, sizeof(float) * D); px += D;
    memcpy(px, a, sizeof(float) * D); px += D;
    memcpy(px, mem, sizeof(float) * D); px += D;
    memcpy(px, POS + (size_t)t * D, sizeof(float) * D);
    rms_norm(x, XIN);
    matvec(FC1, x, HID, XIN, hidden);
    for (int i = 0; i < HID; ++i) if (hidden[i] < 0) hidden[i] = 0;
    matvec(FC2, hidden, D, HID, h);
    memcpy(ra, a, sizeof(ra));
    rms_norm(ra, D);
    for (int d = 0; d < D; ++d) h[d] += LM_COPY_GAIN * ra[d];
    rms_norm(h, D);
    matvec(E, h, V, D, logits);
    for (int i = 0; i < V; ++i) logits[i] *= LM_LOGIT_SCALE;
}

/* ------------------------------------------------------------------ beam search */
typedef struct {
    float lp;
    int len;
    int out[LM_MAX_Q + 1];
    float run[D];
} Hyp;

typedef struct {
    float lp;
    int len;
    int out[LM_MAX_Q + 1];
} Done;

typedef struct {
    float score;
    int hyp;
    int tok;
    int order;
} Cand;

static int count_tok(const int *out, int len, int tok) {
    int n = 0;
    for (int i = 0; i < len; ++i) n += out[i] == tok;
    return n;
}

static void next_logprobs(const Context *c, const Hyp *h, int t, float *logits) {
    int win[NW];
    for (int j = 0; j < NW; ++j) {
        const int idx = h->len - NW + j;
        win[j] = idx >= 0 ? h->out[idx] : BOS;
    }
    float mem[D];
    const float div = sqrtf((float)(t > 1 ? t : 1));
    for (int d = 0; d < D; ++d) mem[d] = h->run[d] / div;
    forward(c, win, mem, t, logits);

    logits[PAD] = logits[UNK] = logits[BOS] = -INFINITY;
    if (h->len < MIN_LEN) logits[EOS] = -INFINITY;
    if (h->len > 0) {
        logits[h->out[h->len - 1]] = -INFINITY;
        for (int i = 0; i < h->len; ++i) {
            const int tk = h->out[i];
            const int limit = strlen(lm_vocab[tk]) > 3 ? 2 : 3;
            if (count_tok(h->out, h->len, tk) >= limit) logits[tk] = -INFINITY;
        }
        if (h->len >= 2) {
            for (int i = 0; i < h->len - 2; ++i)
                if (h->out[i] == h->out[h->len - 2] && h->out[i + 1] == h->out[h->len - 1])
                    logits[h->out[i + 2]] = -INFINITY;
        }
    }
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) if (logits[i] > mx) mx = logits[i];
    double s = 0;
    for (int i = 0; i < V; ++i) s += logits[i] == -INFINITY ? 0.0 : exp((double)logits[i] - mx);
    const float lse = mx + (float)log(s);
    for (int i = 0; i < V; ++i) logits[i] -= lse;
}

static void casing_for(const char *word, char *dst, size_t size) {
    int lo = 0, hi = LM_CASING_COUNT - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        const int c = strcmp(lm_casing_keys[mid], word);
        if (c == 0) { snprintf(dst, size, "%s", lm_casing_values[mid]); return; }
        if (c < 0) lo = mid + 1; else hi = mid - 1;
    }
    snprintf(dst, size, "%s", word);
}

static int detokenize(const int *out, int len, char *dst, size_t size) {
    size_t n = 0;
    int cap_next = 1;
    if (size == 0) return -1;
    dst[0] = 0;
    for (int i = 0; i < len; ++i) {
        char w[96];
        casing_for(lm_vocab[out[i]], w, sizeof(w));
        const int punct = !strcmp(w, ".") || !strcmp(w, ",") || !strcmp(w, "?") || !strcmp(w, "!");
        if (cap_next && !punct) { w[0] = (char)toupper((unsigned char)w[0]); cap_next = 0; }
        if (punct) {
            if (!strcmp(w, ".") || !strcmp(w, "?") || !strcmp(w, "!")) cap_next = 1;
        } else if (n > 0 && n + 1 < size) {
            dst[n++] = ' ';
        }
        for (const char *p = w; *p && n + 1 < size; ++p) dst[n++] = *p;
        dst[n] = 0;
    }
    return (int)n;
}

static int cand_cmp(const void *pa, const void *pb) {
    const Cand *a = (const Cand *)pa, *b = (const Cand *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    return a->order - b->order;  /* stable, like Python's sort */
}

int lm_generate(const char *intro, const char *q1, const char *a1, char *out, size_t out_size) {
    if (!E && lm_init() != 0) return -1;
    const int two = q1 && a1 && q1[0] && a1[0];

    Context *ctx = (Context *)nn_alloc(sizeof(Context));
    float *logp = (float *)nn_alloc(sizeof(float) * V);
    Hyp *live = (Hyp *)nn_alloc(sizeof(Hyp) * BEAM);
    Hyp *next = (Hyp *)nn_alloc(sizeof(Hyp) * BEAM);
    Done *done = (Done *)nn_alloc(sizeof(Done) * MAX_DONE);
    Cand *cands = (Cand *)nn_alloc(sizeof(Cand) * BEAM * BEAM);
    int result = -1;
    if (!ctx || !logp || !live || !next || !done || !cands) goto cleanup;

    build_context(ctx, intro, q1, a1, two);
    int n_live = 1, n_done = 0;
    memset(&live[0], 0, sizeof(Hyp));

    for (int t = 0; t < LM_MAX_Q; ++t) {
        int n_cand = 0;
        for (int hI = 0; hI < n_live; ++hI) {
            next_logprobs(ctx, &live[hI], t, logp);
            /* top-k (k = BEAM), highest first */
            int top[BEAM];
            int nt = 0;
            for (int i = 0; i < V; ++i) {
                if (nt < BEAM) {
                    int p = nt++;
                    while (p > 0 && logp[top[p - 1]] < logp[i]) { top[p] = top[p - 1]; --p; }
                    top[p] = i;
                } else if (logp[i] > logp[top[BEAM - 1]]) {
                    int p = BEAM - 1;
                    while (p > 0 && logp[top[p - 1]] < logp[i]) { top[p] = top[p - 1]; --p; }
                    top[p] = i;
                }
            }
            for (int k = 0; k < nt; ++k) {
                if (logp[top[k]] == -INFINITY) continue;
                cands[n_cand].score = live[hI].lp + logp[top[k]];
                cands[n_cand].hyp = hI;
                cands[n_cand].tok = top[k];
                cands[n_cand].order = n_cand;
                ++n_cand;
            }
        }
        qsort(cands, n_cand, sizeof(Cand), cand_cmp);
        int n_next = 0;
        for (int k = 0; k < n_cand; ++k) {
            if (n_next >= BEAM) break;
            const Hyp *src = &live[cands[k].hyp];
            const int tok = cands[k].tok;
            if (tok == EOS || tok == s_qmark) {
                if (n_done < MAX_DONE) {
                    Done *dn = &done[n_done++];
                    dn->lp = cands[k].score;
                    dn->len = src->len;
                    memcpy(dn->out, src->out, sizeof(int) * src->len);
                    if (tok == s_qmark) dn->out[dn->len++] = tok;
                }
            } else {
                Hyp *dst = &next[n_next++];
                *dst = *src;
                dst->lp = cands[k].score;
                dst->out[dst->len++] = tok;
                for (int d = 0; d < D; ++d) dst->run[d] += E[(size_t)tok * D + d];
            }
        }
        Hyp *tmp = live; live = next; next = tmp;
        n_live = n_next;
        if (!n_live) break;
    }
    for (int hI = 0; hI < n_live && n_done < MAX_DONE; ++hI) {
        done[n_done].lp = live[hI].lp;
        done[n_done].len = live[hI].len;
        memcpy(done[n_done].out, live[hI].out, sizeof(int) * live[hI].len);
        ++n_done;
    }
    if (!n_done) { out[0] = 0; result = 0; goto cleanup; }
    int best = 0;
    float best_score = -INFINITY;
    for (int i = 0; i < n_done; ++i) {
        const float s = done[i].lp / powf((float)(done[i].len > 1 ? done[i].len : 1), LENGTH_PENALTY);
        if (s > best_score) { best_score = s; best = i; }
    }
    result = detokenize(done[best].out, done[best].len, out, out_size);

cleanup:
    nn_free(ctx); nn_free(logp); nn_free(live); nn_free(next); nn_free(done); nn_free(cands);
    return result;
}
