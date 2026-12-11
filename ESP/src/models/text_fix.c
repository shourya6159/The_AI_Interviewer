#include "text_fix.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "nn_common.h"
#include "../model_data/model_data.h"

#define MAXW 64

/* ------------------------------------------------------------------ small string helpers */
typedef struct {
    char *buf;
    size_t len, cap;
} Str;

static void s_putn(Str *s, const char *p, size_t n) {
    while (n-- && s->len + 1 < s->cap) s->buf[s->len++] = *p++;
    s->buf[s->len] = 0;
}

static void s_puts(Str *s, const char *p) { s_putn(s, p, strlen(p)); }

static int is_rsquo(const char *p) {  /* U+2019 right single quotation mark */
    return (unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0x99;
}

static int is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
static int is_alpha(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_alnum(char c) { return is_alpha(c) || (c >= '0' && c <= '9'); }
static int is_word(char c) { return is_alnum(c) || c == '_'; }

/* lowercase copy with U+2019 -> ' */
static void lower_key(const char *src, size_t n, char *dst, size_t size) {
    size_t m = 0;
    for (size_t i = 0; i < n && m + 1 < size; ++i) {
        if (i + 2 < n && is_rsquo(src + i)) { dst[m++] = '\''; i += 2; continue; }
        dst[m++] = (char)tolower((unsigned char)src[i]);
    }
    dst[m] = 0;
}

/* ------------------------------------------------------------------ fuzzy matching (rapidfuzz equivalents) */
static int lcs_len(const char *a, int la, const char *b, int lb) {
    int prev[MAXW + 1], cur[MAXW + 1];
    if (la > MAXW) la = MAXW;
    if (lb > MAXW) lb = MAXW;
    memset(prev, 0, sizeof(int) * (lb + 1));
    for (int i = 1; i <= la; ++i) {
        cur[0] = 0;
        for (int j = 1; j <= lb; ++j)
            cur[j] = a[i - 1] == b[j - 1] ? prev[j - 1] + 1 : (prev[j] > cur[j - 1] ? prev[j] : cur[j - 1]);
        memcpy(prev, cur, sizeof(int) * (lb + 1));
    }
    return prev[lb];
}

/* fuzz.ratio: 100 * (1 - indel_distance / (len_a + len_b)) */
static double ratio(const char *a, const char *b) {
    const int la = (int)strlen(a), lb = (int)strlen(b);
    const int sum = la + lb;
    if (sum == 0) return 100.0;
    const int dist = sum - 2 * lcs_len(a, la, b, lb);
    return 100.0 * (1.0 - (double)dist / sum);
}

static int levenshtein(const char *a, const char *b) {
    int la = (int)strlen(a), lb = (int)strlen(b);
    if (la > MAXW) la = MAXW;
    if (lb > MAXW) lb = MAXW;
    int prev[MAXW + 1], cur[MAXW + 1];
    for (int j = 0; j <= lb; ++j) prev[j] = j;
    for (int i = 1; i <= la; ++i) {
        cur[0] = i;
        for (int j = 1; j <= lb; ++j) {
            int v = prev[j - 1] + (a[i - 1] != b[j - 1]);
            if (prev[j] + 1 < v) v = prev[j] + 1;
            if (cur[j - 1] + 1 < v) v = cur[j - 1] + 1;
            cur[j] = v;
        }
        memcpy(prev, cur, sizeof(int) * (lb + 1));
    }
    return prev[lb];
}

/* Best and second-best ratio over keys. Returns index of the (first) best key, -1 if none. */
static int best_two(const char *query, const char *const *keys, int n, double *best, double *second) {
    int bi = -1;
    *best = -1.0;
    *second = 0.0;
    for (int i = 0; i < n; ++i) {
        const double r = ratio(query, keys[i]);
        if (r > *best) {
            if (bi >= 0) *second = *best;
            *best = r;
            bi = i;
        } else if (r > *second) {
            *second = r;
        }
    }
    return bi;
}

static int find_exact_linear(const char *key, const char *const *keys, int n) {
    for (int i = 0; i < n; ++i) if (!strcmp(keys[i], key)) return i;
    return -1;
}

static int vocab_find(const char *key) {
    int lo = 0, hi = TF_VOCAB_COUNT - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        const int id = tf_vocab_sorted[mid];
        const int c = strcmp(tf_vocab_keys[id], key);
        if (c == 0) return id;
        if (c < 0) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

/* ------------------------------------------------------------------ names */
static const char *fuzzy_name(const char *word, size_t n, const char *const *keys, const char *const *values,
                              int count, double th_short, double th_long, double margin) {
    char q[MAXW];
    lower_key(word, n, q, sizeof(q));
    const int exact = find_exact_linear(q, keys, count);
    if (exact >= 0) return values[exact];
    const int len = (int)strlen(q);
    if (len < 4) return NULL;
    for (int i = 0; i < len; ++i) if (!is_alpha(q[i])) return NULL;
    double best, second;
    const int bi = best_two(q, keys, count, &best, &second);
    if (bi < 0) return NULL;
    if (best < (len <= 5 ? th_short : th_long)) return NULL;
    if (best - second < margin) return NULL;
    const int lk = (int)strlen(keys[bi]);
    const int allowed = (len > lk ? len : lk) <= 6 ? 1 : 2;
    if (levenshtein(q, keys[bi]) > allowed) return NULL;
    return values[bi];
}

/* case-insensitive literal match at p */
static size_t match_ci(const char *p, const char *lit) {
    size_t i = 0;
    for (; lit[i]; ++i) if (tolower((unsigned char)p[i]) != lit[i]) return 0;
    return i;
}

static size_t match_spaces(const char *p) {
    size_t i = 0;
    while (p[i] && is_space(p[i])) ++i;
    return i;
}

/* [A-Za-z][A-Za-z'’-]* */
static size_t match_name_token(const char *p) {
    if (!is_alpha(p[0])) return 0;
    size_t i = 1;
    for (;;) {
        if (is_alpha(p[i]) || p[i] == '\'' || p[i] == '-') ++i;
        else if (is_rsquo(p + i)) i += 3;
        else break;
    }
    return i;
}

/* (\bI['’]m\b|\bI\s+am\b|\bmy\s+name\s+is\b) at text[i]; returns length or 0 */
static size_t match_intro(const char *text, size_t i) {
    if (i > 0 && is_word(text[i - 1])) return 0;
    const char *p = text + i;
    size_t n = 0;
    if (tolower((unsigned char)p[0]) == 'i') {
        if (p[1] == '\'' && tolower((unsigned char)p[2]) == 'm') n = 3;
        else if (is_rsquo(p + 1) && tolower((unsigned char)p[4]) == 'm') n = 5;
        if (n && !is_word(p[n])) return n;
        size_t s = match_spaces(p + 1);
        if (s && match_ci(p + 1 + s, "am") && !is_word(p[1 + s + 2])) return 1 + s + 2;
        return 0;
    }
    if (match_ci(p, "my")) {
        size_t k = 2, s;
        if (!(s = match_spaces(p + k))) return 0;
        k += s;
        if (!match_ci(p + k, "name")) return 0;
        k += 4;
        if (!(s = match_spaces(p + k))) return 0;
        k += s;
        if (!match_ci(p + k, "is")) return 0;
        k += 2;
        if (is_word(p[k])) return 0;
        return k;
    }
    return 0;
}

static int correct_names(const char *text, Str *out) {
    int changes = 0;
    size_t i = 0;
    const size_t len = strlen(text);
    while (i < len) {
        size_t a = match_intro(text, i), s1 = 0, f = 0, s2 = 0, l = 0;
        if (a) s1 = match_spaces(text + i + a);
        if (s1) f = match_name_token(text + i + a + s1);
        if (!a || !s1 || !f) { s_putn(out, text + i, 1); ++i; continue; }
        const char *first = text + i + a + s1;
        s2 = match_spaces(first + f);
        if (s2) l = match_name_token(first + f + s2);
        if (!l) s2 = 0;
        const char *last = first + f + s2;
        const size_t total = a + s1 + f + s2 + l;

        char key[MAXW];
        lower_key(first, f, key, sizeof(key));
        const char *first_fix = NULL;
        const int alias = find_exact_linear(key, tf_alias_keys, TF_ALIAS_COUNT);
        if (alias >= 0) first_fix = tf_alias_values[alias];
        else first_fix = fuzzy_name(first, f, tf_first_keys, tf_first_values, TF_FIRST_COUNT, 78.0, 80.0, 5.0);

        if (!first_fix) { s_putn(out, text + i, total); i += total; continue; }

        s_putn(out, text + i, a + s1);
        s_puts(out, first_fix);
        if (strlen(first_fix) != f || strncmp(first_fix, first, f)) ++changes;
        if (l) {
            s_putn(out, first + f, s2);
            const char *last_fix = fuzzy_name(last, l, tf_last_keys, tf_last_values, TF_LAST_COUNT, 75.0, 78.0, 4.0);
            if (last_fix) {
                s_puts(out, last_fix);
                if (strlen(last_fix) != l || strncmp(last_fix, last, l)) ++changes;
            } else {
                s_putn(out, last, l);
            }
        }
        i += total;
    }
    return changes;
}

/* ------------------------------------------------------------------ vocabulary words */
static int py_isupper(const char *s) {
    int cased = 0;
    for (; *s; ++s) {
        if (*s >= 'a' && *s <= 'z') return 0;
        if (*s >= 'A' && *s <= 'Z') cased = 1;
    }
    return cased;
}

static void restore_case(const char *original, const char *canonical, char *dst, size_t size) {
    int has_lower = 0;
    for (const char *p = canonical; *p; ++p) if (*p >= 'a' && *p <= 'z') has_lower = 1;
    snprintf(dst, size, "%s", canonical);
    if (py_isupper(canonical) || (canonical[0] >= 'A' && canonical[0] <= 'Z' && has_lower)) return;
    if (original[0] >= 'A' && original[0] <= 'Z') dst[0] = (char)toupper((unsigned char)dst[0]);
}

/* Returns 1 and writes the replacement if the word should change. */
static int correct_word(const char *word, size_t n, char *dst, size_t size) {
    char q[MAXW];
    lower_key(word, n, q, sizeof(q));
    const int len = (int)strlen(q);
    if (vocab_find(q) >= 0 || len < 4) return 0;
    int alpha = 0;
    for (int i = 0; i < len; ++i) if (is_alpha(q[i])) alpha = 1;
    if (!alpha) return 0;
    double best, second;
    const int bi = best_two(q, tf_vocab_keys, TF_VOCAB_COUNT, &best, &second);
    if (bi < 0) return 0;
    if (best < (len <= 5 ? TF_MIN_SCORE_SHORT : TF_MIN_SCORE_LONG)) return 0;
    if (best - second < TF_MIN_SCORE_MARGIN) return 0;
    const int lk = (int)strlen(tf_vocab_keys[bi]);
    const int allowed = (len > lk ? len : lk) <= 6 ? 1 : 2;
    if (levenshtein(q, tf_vocab_keys[bi]) > allowed) return 0;
    char orig[MAXW];
    snprintf(orig, sizeof(orig), "%.*s", (int)(n < MAXW - 1 ? n : MAXW - 1), word);
    restore_case(orig, tf_vocab_values[bi], dst, size);
    return strcmp(dst, orig) != 0;
}

/* WORD_RE = [A-Za-z0-9]+(?:['’][A-Za-z0-9]+)* */
static size_t match_word(const char *p) {
    size_t i = 0;
    while (is_alnum(p[i])) ++i;
    if (!i) return 0;
    for (;;) {
        size_t q = 0;
        if (p[i] == '\'') q = 1;
        else if (is_rsquo(p + i)) q = 3;
        if (!q || !is_alnum(p[i + q])) break;
        i += q;
        while (is_alnum(p[i])) ++i;
    }
    return i;
}

static int is_low(const char *word, size_t n, const char *const *low, int n_low) {
    if (!low) return 1;
    char key[MAXW];
    lower_key(word, n, key, sizeof(key));
    for (int i = 0; i < n_low; ++i) if (!strcmp(low[i], key)) return 1;
    return 0;
}

static int correct_words(const char *text, const char *const *low, int n_low, Str *out) {
    int changes = 0;
    size_t i = 0;
    while (text[i]) {
        const size_t n = (i > 0 && is_alnum(text[i - 1])) ? 0 : match_word(text + i);
        if (!n) { s_putn(out, text + i, 1); ++i; continue; }
        char fixed[MAXW * 2];
        if (n < MAXW && is_low(text + i, n, low, n_low) && correct_word(text + i, n, fixed, sizeof(fixed))) {
            s_puts(out, fixed);
            ++changes;
        } else {
            s_putn(out, text + i, n);
        }
        i += n;
    }
    return changes;
}

/* ------------------------------------------------------------------ normalisation */
static void normalize(const char *in, Str *out) {
    /* "…" and "..." -> space, then \s+([,.?!]) -> \1, then collapse whitespace */
    size_t n = strlen(in);
    char *tmp = (char *)nn_alloc(n + 1);
    if (!tmp) { s_puts(out, in); return; }
    size_t m = 0;
    for (size_t i = 0; i < n;) {
        if ((unsigned char)in[i] == 0xE2 && (unsigned char)in[i + 1] == 0x80 && (unsigned char)in[i + 2] == 0xA6) {
            tmp[m++] = ' '; i += 3;
        } else {
            tmp[m++] = in[i++];
        }
    }
    tmp[m] = 0;
    char *tmp2 = (char *)nn_alloc(m + 1);
    if (!tmp2) { nn_free(tmp); s_puts(out, in); return; }
    size_t k = 0;
    for (size_t i = 0; i < m;) {
        if (tmp[i] == '.' && tmp[i + 1] == '.' && tmp[i + 2] == '.') { tmp2[k++] = ' '; i += 3; }
        else tmp2[k++] = tmp[i++];
    }
    tmp2[k] = 0;
    /* drop whitespace runs that precede punctuation */
    m = 0;
    for (size_t i = 0; i < k;) {
        if (is_space(tmp2[i])) {
            size_t j = i;
            while (j < k && is_space(tmp2[j])) ++j;
            if (j < k && strchr(",.?!", tmp2[j])) { i = j; continue; }
            while (i < j) tmp[m++] = tmp2[i++];
        } else {
            tmp[m++] = tmp2[i++];
        }
    }
    tmp[m] = 0;
    /* " ".join(text.split()) */
    int need_space = 0;
    for (size_t i = 0; i < m; ++i) {
        if (is_space(tmp[i])) { need_space = out->len > 0; continue; }
        if (need_space) { s_putn(out, " ", 1); need_space = 0; }
        s_putn(out, tmp + i, 1);
    }
    nn_free(tmp);
    nn_free(tmp2);
}

int tf_correct(const char *in, const char *const *low_words, int n_low, char *out, size_t out_size) {
    if (!out || out_size == 0) return 0;
    const size_t cap = strlen(in) * 2 + 64;
    char *a = (char *)nn_alloc(cap), *b = (char *)nn_alloc(cap);
    if (!a || !b) {
        nn_free(a); nn_free(b);
        snprintf(out, out_size, "%s", in);
        return 0;
    }
    Str sa = {a, 0, cap}, sb = {b, 0, cap}, so = {out, 0, out_size};
    a[0] = b[0] = out[0] = 0;
    normalize(in, &sa);
    int changes = correct_names(a, &sb);
    changes += correct_words(b, low_words, n_low, &so);
    nn_free(a);
    nn_free(b);
    return changes;
}

int tf_keyterm_count(void) { return TF_KEYTERM_COUNT; }
const char *tf_keyterm(int index) { return (index >= 0 && index < TF_KEYTERM_COUNT) ? tf_keyterms[index] : ""; }
