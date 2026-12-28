#include "chat.h"
#include "ggml-backend.h"
#include "prompt_builder.h"
#include "count_context.h"
#include "departure.h"
#include "utf8.h"
#include "../evidence/moltar_evidence.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

int chat_integer(const char *arg) {
    char *end;
    errno = 0;
    long n = strtol(arg, &end, 10);
    return errno || end == arg || *end || n < 0 || n > INT_MAX ? -1 : (int)n;
}

float chat_real(const char *arg) {
    char *end;
    errno = 0;
    float n = strtof(arg, &end);
    return errno || end == arg || *end || !isfinite(n) || n < 0 ? -1 : n;
}

int chat_init(chat_t *c, int context, int threads, float temp, int top_k, float top_p) {
    if (c->verify && c->rag->evidence) {
        fprintf(stderr, "--verify and --evidence cannot be combined\n");
        return -1;
    }
    if (c->rag) c->rag->inspect = c->verify != VERIFY_OFF;
    if (context < 512 || context > MAX_CONTEXT || threads < 1 || threads > 64 ||
        !isfinite(temp) || temp < 0 ||
        !isfinite(top_p) || top_p <= 0 || top_p > 1 || top_k < 0) {
        fprintf(stderr, "Invalid inference settings: check context, threads and sampling options\n");
        return -1;
    }
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    c->model = llama_model_load_from_file(c->model_path, mp);
    if (!c->model) goto fail;
    c->vocab = llama_model_get_vocab(c->model);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = context;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.embeddings = false;
    cp.no_perf = true;
    c->ctx = llama_init_from_model(c->model, cp);
    if (!c->ctx) goto fail;
    /* The runtime can round the allocation up. Respect the requested window
     * and leave space to decode at least one token after the prompt. */
    c->context = context;
    if (llama_n_ctx_seq(c->ctx) < (uint32_t)context) c->context = llama_n_ctx_seq(c->ctx);
    c->limit = c->context - 1;
    if (c->limit > (int)llama_n_batch(c->ctx)) c->limit = llama_n_batch(c->ctx);
    if (c->limit < 1) goto fail;
    c->tokens = malloc(2 * c->limit * sizeof(llama_token));
    if (!c->tokens) goto fail;
    struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    c->sampler = llama_sampler_chain_init(sp);
    if (temp < 0.01f) {
        llama_sampler_chain_add(c->sampler, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(c->sampler, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(c->sampler, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(c->sampler, llama_sampler_init_min_p(0.05f, 1));
        llama_sampler_chain_add(c->sampler, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(c->sampler, llama_sampler_init_penalties(64, 1.1f, 0, 0));
        llama_sampler_chain_add(c->sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    return 0;
fail:
    chat_close(c);
    return -1;
}

void chat_close(chat_t *c) {
    if (c->rag) rag_stop(c->rag);
    free(c->tokens);
    if (c->sampler) llama_sampler_free(c->sampler);
    if (c->ctx) llama_free(c->ctx);
    if (c->model) llama_model_free(c->model);
    llama_backend_free();
}

/* Stage the question before spending tokens on optional material. In a
 * grounded prompt the passages go between the prefix and question. */
static int question(token_buf *b, const char *input, int grounded, int no_think,
                    const char *quote, int *prefix) {
    int rc = append(b, "<|im_start|>user\n", 1, 0);
    if (!rc && grounded) rc = append(b, "Context:\n", 0, 0);
    *prefix = b->length;
    if (!rc && quote) rc = append(b, quote, 0, 0);
    if (!rc && quote) rc = append(b, "\n", 0, 0);
    if (!rc && grounded) rc = append(b, "\nQuestion: ", 0, 0);
    if (!rc) rc = append(b, input, 0, 0);
    if (!rc && grounded) rc = append(b, "\nAnswer using only the context. Be concise.", 0, 0);
    if (!rc) rc = append(b, "<|im_end|>\n<|im_start|>assistant\n", 1, 0);
    if (!rc && no_think) rc = append(b, "<think>\n</think>\n", 1, 0);
    return rc;
}

static int passage(token_buf *b, const char *text) {
    int start = b->length;
    int rc = append(b, text, 0, 0);
    if (!rc) rc = append(b, "\n", 0, 0);
    if (rc) b->length = start;
    return rc;
}

/* Ask for the entire conclusion, including any uncertainty. Keep every
 * source and the literal request in the same user message. The model
 * still generates from an empty assistant turn through its own EOG. */
static int record_question(token_buf *b, const char *input, int no_think,
                           const char *const *docs, int count, const char *note) {
    token_buf work = *b;
    char conclusion[320];
    int n = snprintf(conclusion, sizeof(conclusion), "%s\"\n\nWhat is the exact text in quotes "
                     "after \"Conclusion:\"? Return only that text verbatim.", note);
    if (n < 0 || n >= (int)sizeof(conclusion)) return 413;
    int rc = append(&work, "<|im_start|>user\n", 1, 0);
    if (!rc) rc = append(&work, "Read this record:\n\n", 0, 0);
    for (int i = 0; !rc && i < count; ++i) rc = passage(&work, docs[i]);
    if (!rc) rc = append(&work, "\nRequest: ", 0, 0);
    if (!rc) rc = append(&work, input, 0, 0);
    /* Keep the line break ending the request separate. Tokenizing both
     * newlines together changes the model's response on conflict cases. */
    if (!rc) rc = append(&work, "\n", 0, 0);
    if (!rc) rc = append(&work, "\nConclusion: \"", 0, 0);
    if (!rc) rc = append(&work, conclusion, 0, 0);
    if (!rc) rc = append(&work, "<|im_end|>\n<|im_start|>assistant\n", 1, 0);
    if (!rc && no_think) rc = append(&work, "<think>\n</think>\n", 1, 0);
    if (!rc) *b = work;
    return rc;
}

/* Keep the literal question and complete selected passage together. Never
 * expose an old model answer as evidence for a new numerical claim. */
static int selected_prompt(token_buf *b, const char *input, const char *reference, int no_think) {
    int rc = append(b, "<|im_start|>user\n", 1, 0);
    if (!rc) rc = append(b, input, 0, 0);
    if (!rc) rc = append(b, "\nReference:\n", 0, 0);
    if (!rc) rc = passage(b, reference);
    if (!rc) rc = append(b, "\nReturn just the requested value from the text, "
                         "preserving its sign and any requested units.", 0, 0);
    if (!rc) rc = append(b, "<|im_end|>\n<|im_start|>assistant\n", 1, 0);
    if (!rc && no_think) rc = append(b, "<think>\n</think>\n", 1, 0);
    return rc;
}

static void emit(token_buf *out, const token_buf *work, int offset, int length) {
    memcpy(out->data + out->length, work->data + offset, length * sizeof(llama_token));
    out->length += length;
}

/* Repeated text can fill the retrieval window and hide a competing claim. */
static int truncated_duplicates(const rag_hits_t *hits) {
    if (hits->total <= hits->count) return 0;
    for (int i = 1; i < hits->count; ++i)
        for (int j = 0; j < i; ++j)
            if (!strcmp(hits->text[i], hits->text[j])) return 1;
    return 0;
}

/* An unselected user statement could qualify or correct a document. */
static int only_repeats(const session_t *s, const char *input) {
    if (!s) return 1;
    for (unsigned i = 0; i < s->db.node_count; ++i) {
        if (s->turns[i].valid && !(s->topo[i].flags & LCVDB_FLAG_DELETED) &&
            strcmp(s->turns[i].user, input)) return 0;
    }
    return 1;
}

void chat_evidence(const chat_t *c, const chat_reply *reply, char json[256]) {
    _Static_assert(64 + RAG_TOP_K * 26 <= 256, "evidence JSON capacity");
    const char *mode = c->rag->evidence == EVIDENCE_GUARDED ? "guarded" :
                       c->rag->evidence == EVIDENCE_FILTER ? "filter" : "shadow";
    int scored = reply->candidates && reply->margins[0] != INT_MIN;
    int used = snprintf(json, 256, "{\"mode\":\"%s\",\"decision\":\"%s\",\"candidates\":[",
                        mode, !scored ? "bypass" : reply->deferred ? "defer" :
                        reply->abstained ? "abstain" :
                        c->rag->evidence == EVIDENCE_SHADOW ? "observe" : "select");
    /* At most five [chunk id, signed margin in thousandths] pairs. */
    for (int i = 0; scored && i < reply->candidates; ++i)
        used += snprintf(json+used, 256-used, "%s[%d,%d]", i ? "," : "",
                         reply->candidate_ids[i], reply->margins[i]);
    strcpy(json+used, "]}");
}

void chat_verification(const chat_t *c, const chat_reply *r, char json[256]) {
    _Static_assert(144 + (RAG_TOP_K + MAX_HISTORY) * 12 < 256, "verification JSON capacity");
    int used = snprintf(json, 256, "{\"mode\":\"%s\",\"decision\":\"%s\",\"reason\":\"%s\",\"passage_ids\":[",
                        c->verify == VERIFY_STRICT ? "strict" : "shadow", r->decision,
                        fact_reason_name(r->check.reason));
    int comma = 0;
    for (int i = 0; i < r->passages; ++i) {
        if (r->check.sources & (1u << i))
            used += snprintf(json+used, 256-used, "%s%d", comma++ ? "," : "", r->passage_ids[i]);
    }
    used += snprintf(json+used, 256-used, "],\"history_ids\":[");
    comma = 0;
    for (int i = 0; i < r->history_count; ++i) {
        if (r->check.sources & (1u << (r->passages+i)))
            used += snprintf(json+used, 256-used, "%s%d", comma++ ? "," : "", r->history[i]);
    }
    strcpy(json+used, "]}");
}

/* Use the in-memory snapshot that actually supplied the prompt. Neither a
 * later index read nor a previous assistant reply can establish a fact. */
static void check_sources(const chat_t *c, const char *input, const rag_hits_t *hits, chat_reply *r) {
    fact_source sources[RAG_TOP_K + MAX_HISTORY];
    /* Require the complete snapshot and all model candidates. Outside the
     * prompt allow only proven irrelevance or an exact copy of an
     * idempotent fact already in a document the model received. */
    int n = 0, complete = hits->total == hits->inspected && hits->count == r->passages;
    for (int i = hits->count; complete && i < hits->inspected; ++i) {
        complete = fact_irrelevant(input, hits->text[i]);
        if (!complete && fact_repeatable(input, hits->text[i]))
            for (int j = 0; j < r->passages && !complete; ++j)
                complete = !strcmp(hits->text[j], hits->text[i]);
    }
    for (int i = 0; i < r->passages; ++i) sources[n++] = (fact_source){hits->text[i], 0};
    for (int i = 0; i < r->history_count; ++i)
        sources[n++] = (fact_source){c->memory->turns[r->history[i]].user, 1};
    if (c->memory) {
        int next = 0;
        for (int i = 0; complete && i < (int)c->memory->db.node_count; ++i) {
            if (next < r->history_count && r->history[next] == i) { ++next; continue; }
            const turn_t *t = &c->memory->turns[i];
            if (t->valid && !fact_history_safe(input, t->user, sources+r->passages+next, r->history_count-next))
                complete = 0;
        }
    }
    fact_check(input, sources, n, complete, &r->check);
}

/* Use the same packed sources and snapshot as generation. An inline
 * schedule defines the current question's scope. For a bare lookup, an
 * omitted statement can veto but never supply a departure. */
static void check_departure(const chat_t *c, const char *input, const rag_hits_t *hits, chat_reply *r) {
    departure_request q;
    if (!departure_begin(&q, input)) return;
    int complete = hits->total == r->passages;
    for (int i = 0; i < r->passages; ++i) departure_source(&q, hits->text[i]);
    if (!q.inline_notice && c->memory) {
        for (unsigned i = 0; i < c->memory->db.node_count; ++i) {
            const turn_t *turn = &c->memory->turns[i];
            if (!turn->valid || (c->memory->topo[i].flags & LCVDB_FLAG_DELETED)) continue;
            char buf[1153], bus[5];
            const char *source = turn->user;
            int short_only = 0;
            if (strchr(source, '?') && dep_clean(source, buf, sizeof(buf)) &&
                dep_question(buf, bus, &short_only)) {
                if (!*buf) continue;
                source = buf;
            }
            int visible = 0;
            for (int j = 0; j < r->history_count; ++j)
                if ((int)i == r->history[j]) visible = 1;
            if (!visible) complete = 0;
            else departure_source(&q, source);
        }
    }
    r->departure = departure_finish(&q, complete, r->check.text, sizeof(r->check.text));
}

static int prompt(chat_t *c, const char *input, chat_reply *out) {
    token_buf head = {c->vocab, c->tokens, 0, c->limit};
    token_buf tail = {c->vocab, c->tokens + c->limit, 0, c->limit};
    int rc = append(&head, "<|im_start|>system\n"
        "You are Moltar, a concise and accurate AI assistant. "
        "Answer based on the provided reference information when available. "
        "If the reference does not answer the question, say so. "
        "Do not make up facts.", 1, 1);
    if (!rc) rc = append(&head, "<|im_end|>\n", 1, 0);
    if (rc) return rc;
    tail.capacity -= head.length;
    int prefix;
    rc = question(&tail, input, c->rag->enabled, c->no_think, NULL, &prefix);
    if (rc) return rc;
    int required = tail.length;

    rag_hits_t hits;
    if (rag_retrieve(c->rag, input, &hits, c->model_path)) return 503;
    const char *docs[RAG_TOP_K];
    for (int i = 0; i < hits.count; ++i) docs[i] = hits.text[i];
    if (c->rag->evidence && hits.count && hits.margins[0] != INT_MIN) {
        out->candidates = hits.count;
        for (int i = 0; i < hits.count; ++i) {
            out->candidate_ids[i] = hits.ids[i];
            out->margins[i] = hits.margins[i];
        }
        int guarded = c->rag->evidence == EVIDENCE_GUARDED;
        if (guarded || c->rag->evidence == EVIDENCE_FILTER) {
            size_t best;
            int decision = guarded ?
                mev_decide_guarded(MEV_ALIGNED_V1, input, docs, hits.margins, hits.count, &best) :
                mev_decide(MEV_ALIGNED_V1, hits.margins, hits.count, &best);
            if (decision == MEV_ERROR || decision == MEV_BYPASS) return 503;
            if (guarded && decision == MEV_SELECT && truncated_duplicates(&hits))
                decision = MEV_ABSTAIN;
            out->deferred = decision == MEV_DEFER;
            if (decision == MEV_ABSTAIN || (guarded && out->deferred)) {
                out->abstained = 1;
                return 0;
            }
            if (decision == MEV_SELECT) {
                rc = selected_prompt(&head, input, hits.text[best], c->no_think);
                if (rc) return rc;
                out->passage_ids[out->passages++] = hits.ids[best];
                out->prompt_tokens = head.length;
                return 0;
            }
        }
    }
    for (int i = 0; i < hits.count; ++i) {
        rc = passage(&tail, hits.text[i]);
        if (rc == 500) return rc;
        if (rc) break;
        out->passage_ids[out->passages++] = hits.ids[i];
    }
    if (hits.count && !out->passages) return 413;
    int end_passages = tail.length, repeated = 0;
    int ids[MAX_HISTORY], offsets[MAX_HISTORY], lengths[MAX_HISTORY], matched = 0;
    char reminder[192];
    int named = c->answer_notes == NOTES_ALL && !hits.count && c->memory ?
                recall_name(c->memory, input, reminder, sizeof(reminder)) : -1;
    if (named >= 0) {
        /* Select the historical turn only if it fits in full with the
         * record. Otherwise fall back to the original ranking and prompt. */
        const turn_t *turn = &c->memory->turns[named];
        const char *user = turn->user;
        token_buf work = head;
        rc = exchange(&work, user, turn->answer);
        if (!rc) rc = record_question(&work, input, c->no_think, &user, 1, reminder);
        if (!rc) {
            head = work;
            out->history[out->history_count++] = named;
            goto packed;
        }
        if (rc == 500) return rc;
    }
    int n = c->memory ? recall_rank(c->memory, input, ids, &matched) : 0;
    if (n < 0) return 500;
    /* Pack whole exchanges in priority order, then emit them chronologically. */
    int packed_count = 0;
    for (int i = 0; i < n; ++i) {
        const turn_t *t = &c->memory->turns[ids[i]];
        int start = tail.length;
        rc = exchange(&tail, t->user, t->answer);
        if (rc == 500) return rc;
        if (rc) continue;
        int j = packed_count++;
        while (j && out->history[j-1] > ids[i]) {
            out->history[j] = out->history[j-1];
            offsets[j] = offsets[j-1];
            lengths[j] = lengths[j-1];
            --j;
        }
        out->history[j] = ids[i];
        offsets[j] = start;
        lengths[j] = tail.length - start;
        if (!strcmp(t->user, input)) repeated += lengths[j];
    }
    /* Only a complete set of ranked passages can support a total. Check
     * the fit separately: the old answer to this exact question will be
     * omitted if the note fits, so it must not crowd out its correction. */
    count_note note;
    llama_token scratch[sizeof(note.equation)];
    token_buf total = {c->vocab, scratch, 0, sizeof(note.equation)};
    if (out->passages && out->passages == hits.count && !truncated_duplicates(&hits) &&
        (group_count(input, docs, out->passages, &note) ||
         stated_count(input, docs, out->passages, &note))) {
        int room = tail.capacity - tail.length + repeated;
        if (room < total.capacity) total.capacity = room;
        /* A longer equation must never cost us a total that already fit. */
        if (!note.equation[0] || (rc = append(&total, note.equation, 0, 0)) == 413)
            rc = append(&total, note.total, 0, 0);
        if (rc == 500) return rc;
    }
    /* As with a short total, an earlier answer to the identical question
     * need not be shown again. Never displace a different exchange. */
    if (c->answer_notes != NOTES_OFF && !total.length && out->passages && hits.total == out->passages &&
        n == packed_count && only_repeats(c->memory, input) &&
        count_context(input, docs, out->passages, reminder, sizeof(reminder))) {
        rc = record_question(&head, input, c->no_think, docs, out->passages, reminder);
        if (!rc) goto packed;
        if (rc == 500) return rc;
    }
    int kept = 0;
    for (int i = 0; i < packed_count; ++i) {
        int id = out->history[i];
        if (total.length && !strcmp(c->memory->turns[id].user, input)) continue;
        out->history[kept++] = id;
        emit(&head, &tail, offsets[i], lengths[i]);
    }
    out->history_count = kept;
    /* When one user statement matches a question, quote that statement
     * beside the question. The earlier generated answer may be wrong.
     * Never displace history or the question for this optional quotation. */
    if (!hits.count && matched == 1 && out->history_count == 1 && strchr(input, '?')) {
        const char *user = c->memory->turns[ids[0]].user;
        if (!strchr(user, '?')) {
            int start = head.length, unused;
            rc = question(&head, input, 1, c->no_think, user, &unused);
            if (!rc) goto packed;
            if (rc == 500) return rc;
            head.length = start;
        }
    }
    emit(&head, &tail, 0, prefix);
    emit(&head, &tail, required, end_passages - required);
    emit(&head, &total, 0, total.length);
    emit(&head, &tail, prefix, required - prefix);
packed:
    out->prompt_tokens = head.length;
    if (c->verify) check_sources(c, input, &hits, out);
    else if (!c->no_departure_recovery && !c->rag->evidence)
        check_departure(c, input, &hits, out);
    return 0;
}

static int run_turn(chat_t *c, const char *input, chat_reply *out, FILE *stream,
                    chat_progress_fn progress, void *context) {
    *out = (chat_reply){0};
    if (c->memory && c->memory->db.node_count == MAX_TURNS) return 409;
    if (strlen(input) > MAX_USER_BYTES) return 413;
    if (!utf8_valid(input)) return 400;
    int rc = prompt(c, input, out);
    if (rc) return rc;
    if (out->abstained) {
        strcpy(out->text, "UNKNOWN");
        if (progress && progress(context, out->text, strlen(out->text))) return 500;
        if (c->memory && session_add_turn(c->memory, input, out->text)) return 500;
        if (stream) fputs("Moltar: UNKNOWN\n", stream);
        return 0;
    }

    llama_sampler_reset(c->sampler);
    llama_memory_clear(llama_get_memory(c->ctx), true);
    struct llama_batch batch = llama_batch_get_one(c->tokens, out->prompt_tokens);
    if (llama_decode(c->ctx, batch)) return 500;
    int buffer = c->verify == VERIFY_STRICT || out->departure;
    if (stream && !buffer) { fputs("Moltar: ", stream); fflush(stream); }
    int used = 0;
    for (;;) {
        llama_token tok = llama_sampler_sample(c->sampler, c->ctx, -1);
        if (llama_vocab_is_eog(c->vocab, tok)) { out->stopped = 1; break; }
        /* EOG itself needs no decode. Sample it even after the final slot.
         * Never evict evidence or commit a prefix as a completed answer. */
        if (out->prompt_tokens + out->generated >= c->context) return 422;
        int n = llama_token_to_piece(c->vocab, tok, out->text + used, MAX_ANSWER_BYTES - used, 0, true);
        if (n < 0) return 507;
        if (memchr(out->text + used, 0, n)) return 500;
        if (llama_decode(c->ctx, llama_batch_get_one(&tok, 1))) return 500;
        ++out->generated;
        if (stream && !buffer) {
            fwrite(out->text + used, 1, n, stream);
            fflush(stream);
        }
        used += n;
        if (progress && !buffer && n) {
            out->text[used] = 0;
            if (progress(context, out->text, (size_t)used)) return 500;
        }
    }
    out->text[used] = 0;
    if (stream && !buffer) fputc('\n', stream);
    if (!utf8_valid(out->text)) return 500;
    if (c->verify) out->decision = fact_decision(&out->check, out->text);
    if (buffer) {
        _Static_assert(sizeof(out->check.text) <= sizeof(out->text), "verified answer capacity");
        if (!out->check.text[0] || !utf8_valid(out->check.text)) return 500;
        strcpy(out->text, out->check.text);
        if (progress && progress(context, out->text, strlen(out->text))) return 500;
        if (stream && (fprintf(stream, "Moltar: %s\n", out->text) < 0 || fflush(stream))) return 500;
    }
    if (c->memory && session_add_turn(c->memory, input, out->text)) return 500;
    return 0;
}

int chat_turn(chat_t *c, const char *input, chat_reply *out, FILE *stream) {
    return run_turn(c, input, out, stream, NULL, NULL);
}

int chat_stream(chat_t *c, const char *input, chat_reply *out,
                chat_progress_fn progress, void *context) {
    return run_turn(c, input, out, NULL, progress, context);
}

const char *chat_error(int status) {
    switch (status) {
        case 400: return "invalid UTF-8";
        case 409: return "session full (256 turns); start a new session";
        case 413: return "prompt too long; shorten input or increase context";
        case 422: return "context exhausted before the model stopped; increase context or shorten input";
        case 503: return "retrieval unavailable; check index, model and tools";
        case 507: return "reply exceeds answer storage capacity";
        default: return "inference or turn storage failed";
    }
}
