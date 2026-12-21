/* Moltar evidence scoring. C11, caller-owned inputs, no model loader or I/O. */
#ifndef MOLTAR_EVIDENCE_API_H
#define MOLTAR_EVIDENCE_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { MEV_ALIGNED_V1 = 1, MEV_LEXICAL_V1 = 2 };
enum { MEV_LEXICAL_DIM = 10, MEV_ALIGNED_DIM = 18 };
enum { MEV_MAX_MATCHES = 32, MEV_MAX_DOC_ROWS = 512 };
enum { MEV_ERROR = -1, MEV_BYPASS = 0, MEV_OK = 1 };
enum { MEV_ABSTAIN = 2, MEV_DEFER = 3, MEV_SELECT = 4 };

/* Raw, unstandardized features in the order documented in README.md.
 * On MEV_OK, write floor(1000 * score). Other returns leave outputs intact. */
int mev_score(int profile, const double *features, size_t count, int32_t *margin);

/* A provider writes at most MEV_ALIGNED_DIM doubles and returns the number
 * written, MEV_BYPASS for unsupported questions, or MEV_ERROR on failure.
 * The context is borrowed for this call only. Text is NUL-terminated UTF-8. */
typedef int (*mev_provider)(const char *question, const char *passage,
                            const void *context, double *features);
int mev_evaluate(int profile, mev_provider provider, const void *context,
                 const char *question, const char *passage, int32_t *margin);

/* Supply scored candidates from ONE profile in retrieval order. First wins
 * ties. Only MEV_SELECT writes a zero-based index to selected. Empty input,
 * invalid margins and unknown profiles return MEV_ERROR. */
int mev_decide(int profile, const int32_t *margins, size_t count, size_t *selected);

/* Optional text checks for simple numerical statements. Supply passages in
 * margin order. A selection can still miss a paraphrased or unseen conflict.
 * No reranking. Only MEV_SELECT writes selected. */
int mev_decide_guarded(int profile, const char *question, const char *const *passages,
                       const int32_t *margins, size_t count, size_t *selected);

/* MEV_LEXICAL_V1: raw text, NULL context, space for MEV_LEXICAL_DIM doubles. */
int mev_lexical(const char *question, const char *passage,
                const void *context, double *features);

/* MEV_ALIGNED_V1: supply one best match per real question token, excluding
 * tags, padding and trailing instructions. Use the actual encoder identity,
 * zero-based rows, and space for MEV_ALIGNED_DIM doubles. */
typedef struct {
    float cosine;
    int32_t row;
} mev_match;

typedef struct {
    uint64_t encoder;
    const mev_match *matches;
    size_t count;
} mev_alignment;

uint64_t mev_encoder_id(void);
int mev_aligned(const char *question, const char *passage,
                const void *alignment, double *features);

#ifdef __cplusplus
}
#endif
#endif
