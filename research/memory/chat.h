#ifndef MOLTAR_CHAT_H
#define MOLTAR_CHAT_H

#include "llama.h"
#include "facts.h"
#include "recall.h"
#include "rag_client.h"

#define MAX_CONTEXT 131072
#define DEFAULT_TEMPERATURE 0.0f

/* Zero-initialized chat uses qualified counts. Basic totals work in all modes. */
enum answer_notes_mode { NOTES_COUNTS, NOTES_ALL, NOTES_OFF };

typedef struct {
    const char *model_path;
    struct llama_model *model;
    struct llama_context *ctx;
    struct llama_sampler *sampler;
    const struct llama_vocab *vocab;
    session_t *memory;
    rag_config_t *rag;
    int context, limit, no_think; /* Sequence capacity and prompt capacity. */
    int no_departure_recovery;    /* Opt out of bounded timetable answers. */
    enum answer_notes_mode answer_notes;
    llama_token *tokens;
    enum verify_mode verify;
} chat_t;

typedef struct {
    char text[MAX_ANSWER_BYTES + 1];
    int history[MAX_HISTORY], history_count, passages, prompt_tokens, generated, stopped;
    int passage_ids[RAG_TOP_K];
    int candidates, candidate_ids[RAG_TOP_K], margins[RAG_TOP_K];
    int abstained, deferred;
    fact_result check;
    const char *decision, *departure;
} chat_reply;

/* Malformed command-line numbers return -1, outside all supported ranges. */
int chat_integer(const char *arg);
float chat_real(const char *arg);
int chat_init(chat_t *chat, int context, int threads, float temp, int top_k, float top_p);
void chat_close(chat_t *chat);
/* Return zero only for a complete turn, otherwise an HTTP error code. */
int chat_turn(chat_t *chat, const char *input, chat_reply *out, FILE *stream);
/* Called after each successful token decode with the accumulated bytes,
 * or once with the complete delivery in strict mode or on a checked departure.
 * The last UTF-8 character can be incomplete. Nonzero aborts before storage. */
typedef int (*chat_progress_fn)(void *context, const char *text, size_t length);
int chat_stream(chat_t *chat, const char *input, chat_reply *out,
                chat_progress_fn progress, void *context);
/* Optional diagnostics shared by CLI stderr and HTTP. */
void chat_evidence(const chat_t *c, const chat_reply *reply, char json[256]);
void chat_verification(const chat_t *c, const chat_reply *reply, char json[256]);
const char *chat_error(int status);

#endif
