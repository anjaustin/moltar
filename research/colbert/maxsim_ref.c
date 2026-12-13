/* Portable ColBERT primitives for hosts without SDOT. */
#include "colbert.h"

int32_t colbert_dot_i8(const int8_t *a, const int8_t *b) {
    int32_t score = 0;
    for (int i = 0; i < COLBERT_EMB_DIM; i++) score += a[i] * b[i];
    return score;
}

int32_t colbert_maxsim_i8(const int8_t *query, const int8_t *doc, int n_q, int n_d) {
    if (n_q <= 0 || n_d <= 0) return 0;
    int32_t total = 0;
    for (int q = 0; q < n_q; q++, query += COLBERT_EMB_DIM) {
        int32_t best = INT32_MIN;
        const int8_t *token = doc;
        for (int d = 0; d < n_d; d++, token += COLBERT_EMB_DIM) {
            int32_t score = colbert_dot_i8(query, token);
            if (score > best) best = score;
        }
        total += best;
    }
    return total;
}
