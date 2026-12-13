/* Portable distance kernels for hosts without AArch64 NEON. */
#include "lcvdb.h"

int32_t lcvdb_dot_i8(const int8_t *a, const int8_t *b) {
    int32_t score = 0;
    for (int i = 0; i < LCVDB_VEC_DIM; i++) score += a[i] * b[i];
    return score;
}

void lcvdb_dot_i8_batch4(const int8_t *query, const int8_t *c0, const int8_t *c1,
                        const int8_t *c2, const int8_t *c3, int32_t out[4]) {
    const int8_t *candidates[] = {c0, c1, c2, c3};
    int32_t scores[4];
    for (int i = 0; i < 4; i++) scores[i] = lcvdb_dot_i8(query, candidates[i]);
    for (int i = 0; i < 4; i++) out[i] = scores[i];
}
