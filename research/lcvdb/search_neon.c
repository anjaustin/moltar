/* L-Cache VDB — NEON-optimized HNSW search (split storage, uint16 IDs)
 *
 * Uses inline assembly for dot products to eliminate function call overhead.
 * Both vectors are loaded inside each asm block; no cross-call register state
 * is assumed, so the compiler may use v0-v5 freely between calls.
 */
#include <string.h>
#include <stdint.h>
#include "lcvdb_internal.h"

/* Inline NEON dot product. Both vectors are loaded inside the asm block, so
 * the compiler is free to use v0-v7 between calls; no cross-asm register
 * state is assumed. Only caller-saved v16/v17 are used for the accumulator. */
static inline int32_t dot_i8_inline(const int8_t *a, const int8_t *b) {
    int32_t result;
    __asm__ __volatile__ (
        "ld1    {v0.16b, v1.16b, v2.16b}, [%1]\n\t"
        "ld1    {v3.16b, v4.16b, v5.16b}, [%2]\n\t"
        /* Chunk 0: widen per-chunk to avoid int16 overflow */
        "smull  v6.8h, v0.8b, v3.8b\n\t"
        "smull2 v7.8h, v0.16b, v3.16b\n\t"
        "saddlp v16.4s, v6.8h\n\t"
        "sadalp v16.4s, v7.8h\n\t"
        /* Chunk 1 */
        "smull  v6.8h, v1.8b, v4.8b\n\t"
        "smull2 v7.8h, v1.16b, v4.16b\n\t"
        "sadalp v16.4s, v6.8h\n\t"
        "sadalp v16.4s, v7.8h\n\t"
        /* Chunk 2 */
        "smull  v6.8h, v2.8b, v5.8b\n\t"
        "smull2 v7.8h, v2.16b, v5.16b\n\t"
        "sadalp v16.4s, v6.8h\n\t"
        "sadalp v16.4s, v7.8h\n\t"
        /* Horizontal reduction */
        "addv   s17, v16.4s\n\t"
        "fmov   %w0, s17\n\t"
        : "=r" (result)
        : "r" (a), "r" (b)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "memory"
    );
    return result;
}

int lcvdb_search(const lcvdb_t *db, const int8_t *query,
                 int k, uint16_t *result_ids, int32_t *result_scores) {

    if (!lcvdb_state_valid(db) || db->node_count == 0 || !query ||
        !result_ids || !result_scores || k <= 0)
        return 0;

    uint32_t n = db->node_count;
    lcvdb_topo_t *topo = db->topo_array;
    lcvdb_vec_t  *vecs = db->vec_array;

    /* Visited bitset — only clear bytes needed */
    uint8_t visited[(LCVDB_MAX_NODES + 7) / 8];
    memset(visited, 0, (n + 7) / 8);

    #define VIS_SET(id)  (visited[(id) >> 3] |= (1 << ((id) & 7)))
    #define VIS_TEST(id) (visited[(id) >> 3] & (1 << ((id) & 7)))

    /* Two separate lists: candidates (expansion frontier) + results (top-ef) */
    #define MAX_CAND 256
    int32_t cand_scores[MAX_CAND];
    uint16_t cand_ids[MAX_CAND];
    int cand_count = 0;
    int cand_cursor = 0;

    int32_t res_scores[LCVDB_EF_SEARCH];
    uint16_t res_ids[LCVDB_EF_SEARCH];
    int res_count = 0;

    uint16_t ep = db->entry_point;

    /* Phase 1: Greedy descent through upper layers */
    uint16_t current = ep;
    for (int layer = db->max_level; layer > 0; layer--) {
        int32_t best = dot_i8_inline(query, vecs[current].vector);
        int improved = 1;
        while (improved) {
            improved = 0;
            unsigned int nc = lcvdb_neighbor_limit(&topo[current]);
            for (unsigned int i = 0; i < nc; i++) {
                uint16_t nb = topo[current].neighbors[i];
                if (nb >= n || nb == current)
                    continue;
                if (topo[nb].flags & LCVDB_FLAG_DELETED)
                    continue;
                int32_t s = dot_i8_inline(query, vecs[nb].vector);
                if (s > best) {
                    best = s;
                    current = nb;
                    improved = 1;
                }
            }
        }
    }

    /* Phase 2: Beam search on layer 0 */
    int32_t ep_score = dot_i8_inline(query, vecs[current].vector);
    VIS_SET(current);

    /* Seed both lists (skip deleted from results) */
    if (!(topo[current].flags & LCVDB_FLAG_DELETED)) {
        cand_scores[0] = ep_score;
        cand_ids[0] = current;
        cand_count = 1;
        res_scores[0] = ep_score;
        res_ids[0] = current;
        res_count = 1;
    } else {
        cand_scores[0] = ep_score;
        cand_ids[0] = current;
        cand_count = 1;
    }

    while (cand_cursor < cand_count) {
        /* Pick best unprocessed candidate */
        int best_idx = cand_cursor;
        int32_t best_score = cand_scores[cand_cursor];
        for (int i = cand_cursor + 1; i < cand_count; i++) {
            if (cand_scores[i] > best_score) {
                best_score = cand_scores[i];
                best_idx = i;
            }
        }

        /* Swap best to cursor position */
        if (best_idx != cand_cursor) {
            int32_t ts = cand_scores[cand_cursor];
            cand_scores[cand_cursor] = cand_scores[best_idx];
            cand_scores[best_idx] = ts;
            uint16_t ti = cand_ids[cand_cursor];
            cand_ids[cand_cursor] = cand_ids[best_idx];
            cand_ids[best_idx] = ti;
        }

        /* Early termination: best candidate worse than worst result */
        if (res_count >= LCVDB_EF_SEARCH && best_score <= res_scores[res_count - 1])
            break;

        uint16_t cand = cand_ids[cand_cursor];
        cand_cursor++;

        /* Expand: evaluate all neighbors of this candidate.
         * Inline dot product — no function call overhead. */
        unsigned int nc = lcvdb_neighbor_limit(&topo[cand]);
        for (unsigned int i = 0; i < nc; i++) {
            uint16_t nb = topo[cand].neighbors[i];
            if (nb >= n || nb == cand)
                continue;

            if (VIS_TEST(nb))
                continue;
            VIS_SET(nb);

            int32_t s = dot_i8_inline(query, vecs[nb].vector);

            /* Add to candidate pool for further expansion */
            if (cand_count < MAX_CAND) {
                cand_scores[cand_count] = s;
                cand_ids[cand_count] = nb;
                cand_count++;
            }

            /* Skip deleted nodes for results */
            if (topo[nb].flags & LCVDB_FLAG_DELETED)
                continue;

            /* Insert into results (sorted descending by score) */
            if (res_count < LCVDB_EF_SEARCH) {
                int pos = res_count;
                res_scores[pos] = s;
                res_ids[pos] = nb;
                while (pos > 0 && res_scores[pos] > res_scores[pos - 1]) {
                    int32_t t = res_scores[pos];
                    res_scores[pos] = res_scores[pos - 1];
                    res_scores[pos - 1] = t;
                    uint16_t u = res_ids[pos];
                    res_ids[pos] = res_ids[pos - 1];
                    res_ids[pos - 1] = u;
                    pos--;
                }
                res_count++;
            } else if (s > res_scores[res_count - 1]) {
                int pos = res_count - 1;
                res_scores[pos] = s;
                res_ids[pos] = nb;
                while (pos > 0 && res_scores[pos] > res_scores[pos - 1]) {
                    int32_t t = res_scores[pos];
                    res_scores[pos] = res_scores[pos - 1];
                    res_scores[pos - 1] = t;
                    uint16_t u = res_ids[pos];
                    res_ids[pos] = res_ids[pos - 1];
                    res_ids[pos - 1] = u;
                    pos--;
                }
            }
        }
    }

    /* Copy results */
    int out_count = 0;
    for (int i = 0; i < k && i < res_count; i++) {
        result_ids[i] = res_ids[i];
        result_scores[i] = res_scores[i];
        out_count++;
    }

    return out_count;
}
