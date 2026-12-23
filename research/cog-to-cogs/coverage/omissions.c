/* Run the actual shared source collection step with a controlled prompt
 * boundary and recall list. No model, network, or session writes. */
#include "../../memory/chat.c"
#include <assert.h>

static const char request[] = "Which cabin is Mia staying in?";
static const char kiln[] = "The temperature inside the Jade kiln is 12 °C.";
static char current[] = "Mia is staying in the Blue cabin.";
static char update[] = "Update: Mia is staying in the Elm cabin.";
static char other[] = "Ira is staying in the Elm cabin.";
static char conflicting[] = "Mia is staying in the Fern cabin.";
static char unfamiliar[] = "Mia has moved out of Blue.";
static session_t session;
static rag_hits_t hits;
static chat_reply reply;
static int tests;

static void expect(enum fact_reason reason, unsigned mask) {
    chat_t c = {.memory = &session, .verify = VERIFY_STRICT};
    check_sources(&c, request, &hits, &reply);
    assert(reply.check.reason == reason && reply.check.sources == mask);
    if (reason == FACT_SUPPORTED) assert(!strcmp(reply.check.text, current));
    if (reason == FACT_INCOMPLETE) assert(!strcmp(fact_decision(&reply.check, current), "defer"));
    ++tests;
}

int main(void) {
    session.turns[0] = (turn_t){.user=current, .answer=conflicting, .valid=1};
    reply.history[0] = 0;
    for (int size = 1; size <= RAG_VERIFY_K+1; ++size) {
        hits.total = size;
        hits.count = size < RAG_TOP_K ? size : RAG_TOP_K;
        hits.inspected = size < RAG_VERIFY_K ? size : RAG_VERIFY_K;
        for (int i = 0; i < hits.inspected; ++i) strcpy(hits.text[i], kiln);
        session.db.node_count = reply.history_count = 1;
        for (int fit = 1; fit <= hits.count; ++fit) {
            reply.passages = fit;
            if (fit < hits.count || size > RAG_VERIFY_K) expect(FACT_INCOMPLETE, 0);
            else expect(FACT_SUPPORTED, 1u << fit);
        }
        if (size > RAG_VERIFY_K) continue;
        for (int i = 0; i < hits.inspected; ++i) {
            strcpy(hits.text[i], conflicting);
            if (i < hits.count) expect(FACT_CONFLICT, (1u << i) | (1u << hits.count));
            else expect(FACT_INCOMPLETE, 0);
            strcpy(hits.text[i], unfamiliar);
            expect(i < hits.count ? FACT_SOURCE : FACT_INCOMPLETE, 0);
            strcpy(hits.text[i], other);
            expect(FACT_SUPPORTED, 1u << hits.count);
            strcpy(hits.text[i], current);
            session.db.node_count = reply.history_count = 0;
            if (i < hits.count) expect(FACT_SUPPORTED, 1u << i);
            else expect(FACT_INCOMPLETE, 0); /* only evidence is outside prompt */
            session.db.node_count = reply.history_count = 1;
            if (i < hits.count) expect(FACT_SUPPORTED, (1u << i) | (1u << hits.count));
            else expect(FACT_INCOMPLETE, 0); /* matching statement still vetoes */
            strcpy(hits.text[i], kiln);
        }
    }

    hits.count = hits.total = hits.inspected = reply.passages = 0;
    session.turns[1] = (turn_t){.user=update, .answer=current, .valid=1};
    session.db.node_count = 2;
    expect(FACT_INCOMPLETE, 0); /* omitted update */
    reply.history[0] = 1;
    chat_t c = {.memory = &session, .verify = VERIFY_STRICT};
    check_sources(&c, request, &hits, &reply);
    assert(reply.check.reason == FACT_SUPPORTED && reply.check.sources == 1);
    assert(!strcmp(reply.check.text, "Mia is staying in the Elm cabin."));
    session.turns[0].user = unfamiliar;
    expect(FACT_INCOMPLETE, 0);
    session.turns[0].user = other;
    session.turns[1].user = other;
    session.turns[1].answer = current;
    expect(FACT_MISSING, 0); /* assistant text cannot establish the answer */
    printf("%d prompt, source-position and history checks passed\n", tests+1);
}
