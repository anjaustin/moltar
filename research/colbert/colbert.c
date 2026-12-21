/*
 * colbert.c — ColBERT index implementation (C reference)
 *
 * Provides document storage, quantization, and search.
 * MaxSim dot products are provided by maxsim_neon.S on device.
 */

#include "colbert.h"
#include <string.h>
#include <math.h>

/* ── Initialization ── */

void colbert_init(colbert_t *db,
                  void *token_buf, uint32_t max_tokens,
                  void *doc_buf,   uint32_t max_docs,
                  void *text_buf,  uint32_t max_text)
{
    if (!db) return;
    memset(db, 0, sizeof(*db));
    db->token_embs = (int8_t *)token_buf;
    db->docs       = (colbert_doc_t *)doc_buf;
    db->text_store = (char *)text_buf;
    if (token_buf) db->max_tokens = max_tokens < COLBERT_MAX_TOKENS ? max_tokens : COLBERT_MAX_TOKENS;
    if (doc_buf) db->max_docs = max_docs < COLBERT_MAX_DOCS ? max_docs : COLBERT_MAX_DOCS;
    if (text_buf) db->max_text = max_text < COLBERT_MAX_TEXT ? max_text : COLBERT_MAX_TEXT;
}

/* ── Quantization ── */

void colbert_quantize_f32_to_i8(const float *in, int8_t *out, int dim)
{
    if (!in || !out || dim <= 0) return;
    /* Per-vector absmax quantization */
    float absmax = 0.0f;
    for (int i = 0; i < dim; i++) {
        float a = fabsf(in[i]);
        if (isfinite(a) && a > absmax) absmax = a;
    }

    if (absmax < 1e-10f) {
        memset(out, 0, dim);
        return;
    }

    float scale = 127.0f / absmax;
    for (int i = 0; i < dim; i++) {
        float v = isfinite(in[i]) ? in[i] * scale : 0.0f;
        if (v > 127.0f)  v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        out[i] = (int8_t)(v + (v >= 0 ? 0.5f : -0.5f));
    }
}

/* ── Document Insertion ── */

static int can_add_doc(const colbert_t *db, uint16_t n_tokens,
                       const char *text, uint16_t text_len)
{
    return db && db->n_docs < db->max_docs &&
           n_tokens > 0 && n_tokens <= COLBERT_MAX_DTOKENS &&
           db->n_tokens <= db->max_tokens && n_tokens <= db->max_tokens - db->n_tokens &&
           db->text_used <= db->max_text && text_len <= db->max_text - db->text_used &&
           (text_len == 0 || text != NULL);
}

static int record_doc(colbert_t *db, uint16_t n_tokens,
                      const char *text, uint16_t text_len)
{
    if (text_len) memcpy(db->text_store + db->text_used, text, text_len);
    uint32_t id = db->n_docs++;
    db->docs[id] = (colbert_doc_t){
        .token_offset = db->n_tokens, .token_count = n_tokens,
        .text_offset = db->text_used, .text_len = text_len
    };
    db->n_tokens += n_tokens;
    db->text_used += text_len;
    return (int)id;
}

int colbert_add_doc(colbert_t *db,
                    const float *embeddings, uint16_t n_tokens,
                    const char *text, uint16_t text_len)
{
    if (!embeddings || !can_add_doc(db, n_tokens, text, text_len)) return -1;

    /* Quantize each token embedding */
    for (uint16_t t = 0; t < n_tokens; t++) {
        colbert_quantize_f32_to_i8(
            &embeddings[t * COLBERT_EMB_DIM],
            &db->token_embs[(db->n_tokens + t) * COLBERT_EMB_DIM],
            COLBERT_EMB_DIM
        );
    }

    return record_doc(db, n_tokens, text, text_len);
}

int colbert_add_doc_i8(colbert_t *db,
                       const int8_t *embeddings, uint16_t n_tokens,
                       const char *text, uint16_t text_len)
{
    if (!embeddings || !can_add_doc(db, n_tokens, text, text_len)) return -1;
    memcpy(&db->token_embs[db->n_tokens * COLBERT_EMB_DIM],
           embeddings,
           n_tokens * COLBERT_EMB_DIM);
    return record_doc(db, n_tokens, text, text_len);
}

/* ── Text Retrieval ── */

const char *colbert_get_text(const colbert_t *db, uint16_t doc_id, uint16_t *out_len)
{
    if (!db || !out_len || doc_id >= db->n_docs || doc_id >= db->max_docs) return NULL;
    const colbert_doc_t *doc = &db->docs[doc_id];
    if (db->text_used > db->max_text || doc->text_offset > db->text_used ||
        doc->text_len > db->text_used - doc->text_offset) return NULL;
    *out_len = doc->text_len;
    return db->text_store ? db->text_store + doc->text_offset : "";
}

/* ── Search ── */

static float inverse_norm(const int8_t *v) {
    int32_t sq = colbert_dot_i8(v, v);
    return sq ? 1.0f / sqrtf((float)sq) : 0.0f;
}

int32_t colbert_cosine_maxsim(const int8_t *query, const int8_t *doc, int n_q, int n_d) {
    return colbert_align(query, doc, n_q, n_d, NULL);
}

int32_t colbert_align(const int8_t *query, const int8_t *doc, int n_q, int n_d,
                      colbert_match *matches) {
    if (!query || !doc || n_q < 1 || n_d < 1 ||
        n_q > COLBERT_MAX_QTOKENS || n_d > COLBERT_MAX_DTOKENS) return 0;
    float dscale[COLBERT_MAX_DTOKENS];
    for (int d = 0; d < n_d; d++)
        dscale[d] = inverse_norm(doc + d * COLBERT_EMB_DIM);
    double sum = 0;
    for (int q = 0; q < n_q; q++, query += COLBERT_EMB_DIM) {
        float best = -INFINITY;
        int row = 0;
        for (int d = 0; d < n_d; d++) {
            float dot = colbert_dot_i8(query, doc + d * COLBERT_EMB_DIM) * dscale[d];
            if (dot > best) { best = dot; row = d; }
        }
        float cosine = best * inverse_norm(query);
        if (matches) matches[q] = (colbert_match){cosine, row};
        sum += cosine;
    }
    return (int32_t)lround(sum * 1000000.0);
}

/* Keep the worst hit at the root; match the disk index's ID tie-break. */
static int worse(colbert_result_t a, colbert_result_t b) {
    return a.score < b.score || (a.score == b.score && a.doc_id > b.doc_id);
}

static void topk_insert(colbert_result_t *heap, int *heap_size, int k,
                         uint16_t doc_id, int32_t score)
{
    if (*heap_size < k) {
        /* Heap not full — add to end and sift up */
        int i = *heap_size;
        heap[i].doc_id = doc_id;
        heap[i].score  = score;
        heap[i].reserved = 0;
        (*heap_size)++;
        /* Sift up (min-heap: parent <= children) */
        while (i > 0) {
            int parent = (i - 1) / 2;
            if (!worse(heap[i], heap[parent])) break;
            colbert_result_t tmp = heap[parent];
            heap[parent] = heap[i];
            heap[i] = tmp;
            i = parent;
        }
    } else if (score > heap[0].score) {
        /* Replace minimum and sift down */
        heap[0].doc_id = doc_id;
        heap[0].score  = score;
        heap[0].reserved = 0;
        int i = 0;
        for (;;) {
            int left  = 2 * i + 1;
            int right = 2 * i + 2;
            int smallest = i;
            if (left < k && worse(heap[left], heap[smallest]))
                smallest = left;
            if (right < k && worse(heap[right], heap[smallest]))
                smallest = right;
            if (smallest == i) break;
            colbert_result_t tmp = heap[smallest];
            heap[smallest] = heap[i];
            heap[i] = tmp;
            i = smallest;
        }
    }
}

/* Sort results descending by score (simple insertion sort for small k) */
static void sort_results_desc(colbert_result_t *results, int n)
{
    for (int i = 1; i < n; i++) {
        colbert_result_t key = results[i];
        int j = i - 1;
        while (j >= 0 && worse(results[j], key)) {
            results[j + 1] = results[j];
            j--;
        }
        results[j + 1] = key;
    }
}

int colbert_search(const colbert_t *db,
                   const float *query_embs, uint16_t n_qtokens,
                   colbert_result_t *results, int k)
{
    if (!query_embs || n_qtokens == 0 || n_qtokens > COLBERT_MAX_QTOKENS) return 0;

    /* Quantize query */
    int8_t query_i8[COLBERT_MAX_QTOKENS * COLBERT_EMB_DIM];
    for (uint16_t t = 0; t < n_qtokens; t++) {
        colbert_quantize_f32_to_i8(
            &query_embs[t * COLBERT_EMB_DIM],
            &query_i8[t * COLBERT_EMB_DIM],
            COLBERT_EMB_DIM
        );
    }

    return colbert_search_i8(db, query_i8, n_qtokens, results, k);
}

int colbert_search_i8(const colbert_t *db,
                      const int8_t *query_embs, uint16_t n_qtokens,
                      colbert_result_t *results, int k)
{
    if (!db || !query_embs || !results || n_qtokens == 0 || n_qtokens > COLBERT_MAX_QTOKENS ||
        db->n_docs == 0 || db->n_docs > db->max_docs || db->n_tokens > db->max_tokens ||
        k <= 0) return 0;
    if (k > COLBERT_TOP_K) k = COLBERT_TOP_K;

    int heap_size = 0;

    for (uint32_t d = 0; d < db->n_docs; d++) {
        const colbert_doc_t *doc = &db->docs[d];
        if (doc->token_count == 0 || doc->token_count > COLBERT_MAX_DTOKENS ||
            doc->token_offset > db->n_tokens ||
            doc->token_count > db->n_tokens - doc->token_offset) continue;
        const int8_t *doc_embs = &db->token_embs[doc->token_offset * COLBERT_EMB_DIM];

        int32_t score = colbert_cosine_maxsim(query_embs, doc_embs,
                                           n_qtokens, doc->token_count);

        topk_insert(results, &heap_size, k, (uint16_t)d, score);
    }

    /* Sort results descending by score */
    sort_results_desc(results, heap_size);

    return heap_size;
}
