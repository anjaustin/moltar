/* L-Cache VDB — exact scan and optional single-layer graph search
 *
 * C control flow with NEON dot products via distance.S.
 * Uses separate candidate and result lists (standard two-list approach).
 * Skips deleted nodes (tombstone flag in topology).
 * Returns actual number of results found.
 */
#include <string.h>
#include <stdint.h>
#include "lcvdb_internal.h"

/* Use NEON dot product from distance.S */
#define dot_i8_ref lcvdb_dot_i8

/* Wide requests use the caller's buffers as a heap, with the worst result
 * at the root. Avoid shifting up to 65535 results on each insertion. */
static int worse(const uint16_t *ids, const int32_t *scores, int a, int b) {
    return scores[a] < scores[b] || (scores[a] == scores[b] && ids[a] > ids[b]);
}

static void swap(uint16_t *ids, int32_t *scores, int a, int b) {
    uint16_t id = ids[a]; ids[a] = ids[b]; ids[b] = id;
    int32_t score = scores[a]; scores[a] = scores[b]; scores[b] = score;
}

static void sift_down(uint16_t *ids, int32_t *scores, int n) {
    for (int i = 0; 2*i+1 < n;) {
        int child = 2*i+1;
        if (child+1 < n && worse(ids, scores, child+1, child)) ++child;
        if (!worse(ids, scores, child, i)) break;
        swap(ids, scores, i, child);
        i = child;
    }
}

static int wide_search(const lcvdb_t *db, const int8_t *query, int k,
                       uint16_t *ids, int32_t *scores) {
    int count = 0;
    for (uint32_t id = 0; id < db->node_count; ++id) {
        if (db->topo_array[id].flags & LCVDB_FLAG_DELETED) continue;
        int32_t score = lcvdb_dot_i8(query, db->vec_array[id].vector);
        if (count < k) {
            int i = count++;
            ids[i] = (uint16_t)id;
            scores[i] = score;
            while (i && worse(ids, scores, i, (i-1)/2)) {
                swap(ids, scores, i, (i-1)/2);
                i = (i-1)/2;
            }
        } else if (score > scores[0]) {
            ids[0] = (uint16_t)id;
            scores[0] = score;
            sift_down(ids, scores, count);
        }
    }
    for (int i = count-1; i > 0; --i) {
        swap(ids, scores, 0, i);
        sift_down(ids, scores, i);
    }
    return count;
}

/* Small k: maintain a sorted result array and reject worse scores early. */
static int exact_search(const lcvdb_t *db, const int8_t *query, int k,
                        uint16_t *ids, int32_t *scores) {
    if (k > LCVDB_EF_SEARCH) return wide_search(db, query, k, ids, scores);
    int count = 0;
    for (uint32_t id = 0; id < db->node_count; ++id) {
        if (db->topo_array[id].flags & LCVDB_FLAG_DELETED) continue;
        int32_t score = lcvdb_dot_i8(query, db->vec_array[id].vector);
        if (count == k && score <= scores[k-1]) continue;
        int pos = count < k ? count++ : k-1;
        while (pos && score > scores[pos-1]) {
            ids[pos] = ids[pos-1];
            scores[pos] = scores[pos-1];
            --pos;
        }
        ids[pos] = (uint16_t)id;
        scores[pos] = score;
    }
    return count;
}

int lcvdb_search(const lcvdb_t *db, const int8_t *query,
                 int k, uint16_t *result_ids, int32_t *result_scores) {
    if (!lcvdb_state_valid(db) || !query || !result_ids || !result_scores || k <= 0)
        return 0;
    return exact_search(db, query, k, result_ids, result_scores);
}

int lcvdb_search_graph(const lcvdb_t *db, const int8_t *query,
                       int k, uint16_t *result_ids, int32_t *result_scores) {
    if (!lcvdb_state_valid(db) || db->node_count == 0 || !query ||
        !result_ids || !result_scores || k <= 0)
        return 0;

    uint32_t n = db->node_count;
    if (k > LCVDB_EF_SEARCH)
        return exact_search(db, query, k, result_ids, result_scores);
    lcvdb_topo_t *topo = db->topo_array;
    lcvdb_vec_t  *vecs = db->vec_array;

    /* The count was checked against both capacity and the uint16 ID space. */
    uint8_t visited[(LCVDB_MAX_NODES + 7) / 8];
    memset(visited, 0, (n + 7) / 8);

    #define VIS_SET(id)  (visited[(id) >> 3] |= (1 << ((id) & 7)))
    #define VIS_TEST(id) (visited[(id) >> 3] & (1 << ((id) & 7)))

    /* Two separate lists:
     *   candidates: nodes to expand, unordered, pick best each step
     *   results:    top-ef results sorted descending by score
     */
    #define MAX_CAND (LCVDB_EF_SEARCH * LCVDB_M)
    int32_t cand_scores[MAX_CAND];
    uint16_t cand_ids[MAX_CAND];
    int cand_count = 0;
    int cand_cursor = 0;

    int32_t res_scores[LCVDB_EF_SEARCH];
    uint16_t res_ids[LCVDB_EF_SEARCH];
    int res_count = 0;

    uint16_t current = db->entry_point;
    if (db->max_level > 0)
        current = lcvdb_greedy_start(db, query, n, 1, dot_i8_ref);

    /* Beam search seeded from the greedy walk. */
    int32_t ep_score = dot_i8_ref(query, vecs[current].vector);
    VIS_SET(current);

    /* Seed both lists (skip if entry is deleted) */
    if (!(topo[current].flags & LCVDB_FLAG_DELETED)) {
        cand_scores[0] = ep_score;
        cand_ids[0] = current;
        cand_count = 1;

        res_scores[0] = ep_score;
        res_ids[0] = current;
        res_count = 1;
    } else {
        /* Still add to candidates for expansion even if deleted */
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

        /* Expand: evaluate all neighbors */
        unsigned int nc = lcvdb_neighbor_limit(&topo[cand]);
        for (unsigned int i = 0; i < nc; i++) {
            uint16_t nb = topo[cand].neighbors[i];

            if (nb >= n || nb == cand)
                continue;
            if (VIS_TEST(nb))
                continue;
            VIS_SET(nb);

            int32_t s = dot_i8_ref(query, vecs[nb].vector);

            /* Add ALL unvisited neighbors to candidate pool */
            if (cand_count < MAX_CAND) {
                cand_scores[cand_count] = s;
                cand_ids[cand_count] = nb;
                cand_count++;
            }

            /* Skip deleted nodes for results */
            if (topo[nb].flags & LCVDB_FLAG_DELETED)
                continue;

            /* Insert into results (sorted descending) */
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

    if (res_count < k)
        return exact_search(db, query, k, result_ids, result_scores);

    /* Copy results */
    int out_count = 0;
    for (int i = 0; i < k && i < res_count; i++) {
        result_ids[i] = res_ids[i];
        result_scores[i] = res_scores[i];
        out_count++;
    }

    return out_count;
}
